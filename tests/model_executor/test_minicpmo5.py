# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import regex as re
from PIL import Image

from vllm.assets.audio import AudioAsset
from vllm.model_executor.models.minicpmo5 import MiniCPMO5_0
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect


def test_minicpmo_version_dispatch(tmp_path):
    """A shared HF architecture must not share model capabilities across versions."""
    from transformers import Qwen3_5MoeTextConfig

    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader.utils import get_model_cls
    from vllm.model_executor.models.minicpmo import MiniCPMO

    # Use the 5.0 text backbone locally without loading checkpoint code.
    Qwen3_5MoeTextConfig(architectures=["MiniCPMO"]).save_pretrained(tmp_path)
    for version in (None, "4.5", "5.0", 5.0, "5.0.0", "2.6"):
        overrides = {"model_type": "minicpmo"}
        if version is not None:
            overrides["version"] = version
        config = ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            hf_overrides=overrides,
        )
        is_o5 = version in ("5.0", 5.0, "5.0.0")
        assert config.architecture == ("MiniCPMO5_0" if is_o5 else "MiniCPMO")
        assert config.is_hybrid is is_o5
        assert get_model_cls(config) is (MiniCPMO5_0 if is_o5 else MiniCPMO)


@pytest.mark.parametrize("model_id", ["openbmb/MiniCPM-o-4_5", "openbmb/MiniCPM-o-5_0"])
def test_minicpmo_audio_prompt(model_id):
    """Non-streaming chat wraps a multi-second clip in one pair of markers."""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    config = ModelConfig(model=maybe_model_redirect(model_id), trust_remote_code=True)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    audio = np.zeros(33600, dtype=np.float32)  # 2.1 seconds at 16 kHz
    result = processor(
        "(<audio>./</audio>)",
        mm_items=processor.info.parse_mm_data({"audio": [audio]}),
        hf_processor_mm_kwargs={},
    )
    tokenizer = processor.info.get_tokenizer()
    expected = "<|audio_start|>" + "<unk>" * 21 + "<|audio_end|>"
    assert result["prompt_token_ids"] == tokenizer.encode(
        expected, add_special_tokens=False
    )


def test_minicpmo5_weight_mapping():
    """The window merger has unused SigLIP weights alongside its active MLP."""
    mapper = MiniCPMO5_0.hf_to_vllm_mapper
    assert mapper.apply_list(
        [
            "llm.model.layers.0.mlp.experts.gate_up_proj",
            "resampler.mlp.0.mlp.2.weight",
            "vit_merger.mlp.fc1.weight",
            "vit_merger.layer_norm2.weight",
            "vit_merger.linear_1.weight",
            "audio_projection_layer.linear1.weight",
            "tts.emb_text.weight",
        ]
    ) == [
        "language_model.model.layers.0.mlp.experts.gate_up_proj",
        "merger.mlp.0.linear_2.weight",
        "vit_merger.linear_1.weight",
        "audio_projection_layer.linear1.weight",
    ]


def test_minicpmo5_mixed_audio_image(vllm_runner):
    """Audio before an image must not displace the visual embeddings."""
    audio = AudioAsset("mary_had_lamb").audio_and_sample_rate
    with vllm_runner(
        maybe_model_redirect("openbmb/MiniCPM-o-5_0"),
        trust_remote_code=True,
        enforce_eager=True,
        moe_backend="triton",
        enable_chunked_prefill=True,
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.94,
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
    ) as runner:
        outputs = runner.llm.generate(
            {
                "prompt": (
                    "<|im_start|>user\n(<audio>./</audio>)\n<|image_pad|>\n"
                    "What color is the image? Reply with one English word."
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                "multi_modal_data": {
                    "audio": audio,
                    "image": Image.new("RGB", (448, 448), color="red"),
                },
                "mm_processor_kwargs": {"downsample_mode": "4x"},
            },
            SamplingParams(temperature=0, max_tokens=16),
        )
        transcript = runner.llm.generate(
            {
                "prompt": (
                    "<|im_start|>user\n(<audio>./</audio>)\n"
                    "Transcribe the audio in English."
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                "multi_modal_data": {"audio": audio},
            },
            SamplingParams(temperature=0, max_tokens=64),
        )
        tokenizer = runner.llm.get_tokenizer()
        prompt_ids = transcript[0].prompt_token_ids
        assert prompt_ids is not None
        for marker in ("<|audio_start|>", "<|audio_end|>"):
            marker_id = tokenizer.convert_tokens_to_ids(marker)
            assert prompt_ids.count(marker_id) == 1
    assert re.search(r"\bred\b", outputs[0].outputs[0].text.lower())
    assert "little lamb" in transcript[0].outputs[0].text.lower()


def test_minicpmo5_4x_resize_uses_four_patch_alignment():
    """4x changes embedding count but keeps the same resized pixels as 16x."""
    from vllm.model_executor.models.minicpmo5 import MiniCPMO5ImageProcessor

    processor = MiniCPMO5ImageProcessor(patch_size=14, scale_resolution=448)
    image = Image.new("RGB", (104, 27))
    for mode in ("4x", "16x"):
        out = processor([image], downsample_mode=mode, return_tensors="pt")
        assert out["target_sizes"].tolist() == [[16, 64]]
