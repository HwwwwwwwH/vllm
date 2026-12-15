# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import re

from PIL import Image

from vllm.assets.audio import AudioAsset
from vllm.model_executor.models.minicpmo5 import MiniCPMO5ForConditionalGeneration
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect


def test_minicpmo5_weight_mapping():
    """The window merger has unused SigLIP weights alongside its active MLP."""
    mapper = MiniCPMO5ForConditionalGeneration.hf_to_vllm_mapper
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
