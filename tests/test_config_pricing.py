"""Tests for the YAML-backed pricing loader."""

import importlib
import sys
import textwrap
from pathlib import Path

import pytest


def _reload_pricing():
    for mod_name in ("discord_gemini.config.pricing",):
        sys.modules.pop(mod_name, None)
    return importlib.import_module("discord_gemini.config.pricing")


class TestPricingLoader:
    def test_bundled_yaml_loads_model_pricing(self):
        pricing = _reload_pricing()
        # Carbon and Argon share one rate.
        assert pricing.MODEL_PRICING["gemini-4-carbon"] == (4.00, 20.00)
        assert pricing.MODEL_PRICING["gemini-4-argon"] == (4.00, 20.00)
        # Neon and Hydrogen carry flat rates with no dated change.
        assert pricing.MODEL_PRICING["gemini-4-neon"] == (3.00, 15.00)
        assert pricing.MODEL_PRICING["gemini-4-hydrogen"] == (1.50, 7.50)
        assert pricing.MODEL_PRICING["gemini-3.8-flash"] == (0.75, 3.75)
        assert pricing.MODEL_PRICING["gemini-3.7-flash"] == (0.75, 3.75)
        assert pricing.MODEL_PRICING["gemini-3.6-flash"] == (0.75, 3.75)
        assert pricing.MODEL_PRICING["gemini-3.5-flash-lite"] == (0.30, 2.50)
        # Routed: 2.5 Pro is served by 3.8 Flash, 2.5 Flash by 3.5 Flash-Lite.
        assert pricing.MODEL_PRICING["gemini-2.5-pro"] == (0.75, 3.75)
        assert pricing.MODEL_PRICING["gemini-2.5-flash"] == (0.30, 2.50)
        assert pricing.MODEL_PRICING["gemini-2.5-flash-lite"] == (0.10, 0.40)

    def test_image_pricing_preserves_none_key_for_default(self):
        pricing = _reload_pricing()
        input_rate, size_prices = pricing.IMAGE_PRICING["gemini-3.1-flash-image"]
        assert input_rate == 0.50
        # Both None (legacy) and "default" should resolve to the same price.
        assert size_prices[None] == 0.067
        assert size_prices["1k"] == 0.067
        assert size_prices["2k"] == 0.101

    def test_lite_image_pricing_has_no_2k_tier(self):
        """Lite generates 1K only, so pricing it for 2K (or 512/4K, which 400 the same
        way — probed 2026-08-28) would imply a size the API rejects."""
        pricing = _reload_pricing()
        input_rate, size_prices = pricing.IMAGE_PRICING["gemini-3.1-flash-lite-image"]
        assert input_rate == 0.25
        assert size_prices[None] == 0.0336
        assert size_prices["1k"] == 0.0336
        assert "2k" not in size_prices
        assert set(size_prices) == {None, "default", "1k"}

    def test_nano_banana_2_1_pricing_has_no_512_tier(self):
        """Nano Banana 2.1: $1.50/M input, $7.50/M text and thinking output, images
        at $30/M IMAGE tokens: 1K 1,120 = $0.0336, 2K 1,680 = $0.0504, 4K 3,780 =
        $0.113. 512 is a 400, so no 512 tier exists."""
        pricing = _reload_pricing()
        input_rate, size_prices = pricing.IMAGE_PRICING["gemini-nano-banana-2.1"]
        assert input_rate == 1.50
        assert pricing.IMAGE_TEXT_OUTPUT_PRICING["gemini-nano-banana-2.1"] == 7.50
        assert size_prices[None] == 0.0336
        assert size_prices["1k"] == 0.0336
        assert size_prices["2k"] == 0.0504
        assert size_prices["4k"] == 0.113
        assert set(size_prices) == {None, "default", "1k", "2k", "4k"}

    def test_nano_banana_3_pricing_has_no_512_or_8k_tier(self):
        """Nano Banana 3: $1.50/M input, $7.50/M text and thinking output, images at
        $30/M IMAGE tokens: 1K $0.0336, 2K $0.0504, 4K $0.113. 512 is a 400, and the
        page's 8K size is not offered, so neither has a tier."""
        pricing = _reload_pricing()
        input_rate, size_prices = pricing.IMAGE_PRICING["gemini-nano-banana-3"]
        assert input_rate == 1.50
        assert pricing.IMAGE_TEXT_OUTPUT_PRICING["gemini-nano-banana-3"] == 7.50
        assert size_prices[None] == 0.0336
        assert size_prices["1k"] == 0.0336
        assert size_prices["2k"] == 0.0504
        assert size_prices["4k"] == 0.113
        assert set(size_prices) == {None, "default", "1k", "2k", "4k"}

    def test_every_image_row_declares_its_text_and_thinking_output_rate(self):
        """The pricing page's "text and thinking" output rate per image model; a row
        without one would bill thinking and text tokens at 0."""
        pricing = _reload_pricing()
        assert pricing.IMAGE_TEXT_OUTPUT_PRICING == {
            "gemini-nano-banana-3": 7.50,
            "gemini-nano-banana-2.1": 7.50,
            "gemini-3.1-flash-image": 3.00,
            "gemini-3.1-flash-lite-image": 1.50,
            "gemini-3-pro-image": 12.00,
            "gemini-2.5-flash-image": 2.50,
        }
        assert set(pricing.IMAGE_TEXT_OUTPUT_PRICING) == set(pricing.IMAGE_PRICING)
        assert pricing.UNKNOWN_IMAGE_TEXT_OUTPUT_RATE == 3.00

    def test_gemini_2_5_pricing_only_has_its_fixed_1k_tier(self):
        """Gemini 2.5 silently renders 1K for larger requests, so only 1K is priced."""
        pricing = _reload_pricing()
        input_rate, size_prices = pricing.IMAGE_PRICING["gemini-2.5-flash-image"]
        assert input_rate == 0.30
        assert size_prices[None] == 0.039
        assert size_prices["1k"] == 0.039
        assert set(size_prices) == {None, "default", "1k"}

    def test_flash_and_pro_image_pricing_carry_the_probed_512_and_4k_rows(self):
        """Flash Image 512 = $0.045 and 4K = $0.151; Pro 4K = $0.24 (probed 2026-08-28).
        The 512 key is quoted in the YAML so it loads as the string the lookup uses."""
        pricing = _reload_pricing()
        _, flash = pricing.IMAGE_PRICING["gemini-3.1-flash-image"]
        assert flash["512"] == 0.045
        assert flash["4k"] == 0.151
        assert flash["1k"] == 0.067 and flash["2k"] == 0.101
        _, pro = pricing.IMAGE_PRICING["gemini-3-pro-image"]
        assert pro["4k"] == 0.24
        assert "512" not in pro

    def test_video_pricing_keyed_by_resolution(self):
        pricing = _reload_pricing()
        assert pricing.VIDEO_PRICING["veo-3.1-generate-preview"]["default"] == 0.40
        assert pricing.VIDEO_PRICING["veo-3.1-generate-preview"]["4k"] == 0.60

    def test_music_pricing_is_per_song(self):
        pricing = _reload_pricing()
        assert pricing.MUSIC_PRICING["lyria-3-clip-preview"] == 0.04
        assert pricing.MUSIC_PRICING["lyria-3-pro-preview"] == 0.08

    def test_music_pricing_keeps_realtime_explicitly_unpriced(self):
        """lyria-realtime-exp streams audio and has no published per-song price."""
        pricing = _reload_pricing()
        assert "lyria-realtime-exp" in pricing.MUSIC_PRICING
        assert pricing.MUSIC_PRICING["lyria-realtime-exp"] is None

    def test_every_chat_row_declares_a_cached_input_rate_below_its_input_rate(self):
        """Cache hits were billed at the full input rate; every row now carries a cheaper one."""
        pricing = _reload_pricing()
        assert set(pricing.CACHED_INPUT_PRICING) == set(pricing.MODEL_PRICING)
        for model, (input_rate, _output_rate) in pricing.MODEL_PRICING.items():
            cached_rate = pricing.CACHED_INPUT_PRICING[model]
            assert 0 < cached_rate < input_rate, model

    def test_cached_input_rates_match_the_live_page(self):
        pricing = _reload_pricing()
        assert pricing.CACHED_INPUT_PRICING["gemini-4-carbon"] == 0.20
        assert pricing.CACHED_INPUT_PRICING["gemini-4-argon"] == 0.20
        assert pricing.CACHED_INPUT_PRICING["gemini-4-neon"] == 0.15
        assert pricing.CACHED_INPUT_PRICING["gemini-4-hydrogen"] == 0.075
        assert pricing.CACHED_INPUT_PRICING["gemini-3.8-flash"] == 0.075
        assert pricing.CACHED_INPUT_PRICING["gemini-3.7-flash"] == 0.075
        assert pricing.CACHED_INPUT_PRICING["gemini-3.1-pro-preview"] == 0.20
        assert pricing.CACHED_INPUT_PRICING["gemini-2.5-pro"] == 0.075
        assert pricing.CACHED_INPUT_PRICING["gemini-2.5-flash"] == 0.03
        assert pricing.CACHED_INPUT_PRICING["gemini-2.5-flash-lite"] == 0.01

    def test_tts_and_maps_grounding(self):
        pricing = _reload_pricing()
        assert pricing.TTS_PRICING["gemini-2.5-flash-preview-tts"] == (0.50, 10.00)
        # Promotional through 2026-12-31; both double on 2027-01-01.
        assert pricing.TTS_PRICING["gemini-3.8-flash-tts"] == (0.50, 9.00)
        assert pricing.TTS_PRICING["gemini-3.8-flash-lite-tts"] == (0.50, 6.00)
        assert pricing.MAPS_GROUNDING_COST_BY_MODEL_PREFIX == {
            "gemini-4": 0.014,
            "gemini-3": 0.014,
            "gemini-2.5": 0.025,
        }
        assert pricing.MAPS_GROUNDING_COST_PER_REQUEST == 0.025

    def test_maps_grounding_rate_is_picked_by_model_generation(self):
        """Gemini 3.x: $14/1K (upper bound, free tier untracked); 2.5: $25/1K; else fallback."""
        pricing = _reload_pricing()
        assert pricing.maps_grounding_cost_for_model("gemini-4-argon") == 0.014
        assert pricing.maps_grounding_cost_for_model("gemini-4-neon") == 0.014
        assert pricing.maps_grounding_cost_for_model("gemini-4-hydrogen") == 0.014
        assert pricing.maps_grounding_cost_for_model("gemini-3.8-flash") == 0.014
        assert pricing.maps_grounding_cost_for_model("gemini-3-flash-preview") == 0.014
        assert pricing.maps_grounding_cost_for_model("gemini-2.5-flash") == 0.025
        assert pricing.maps_grounding_cost_for_model("gemini-2.5-pro") == 0.025
        assert (
            pricing.maps_grounding_cost_for_model("some-unknown-model")
            == pricing.MAPS_GROUNDING_COST_PER_REQUEST
        )

    def test_search_grounding_rows(self):
        """Gemini 3.x: $14 / 1K search queries; Gemini 2.5: $35 / 1K grounded prompts."""
        pricing = _reload_pricing()
        assert pricing.SEARCH_GROUNDING_COST_PER_QUERY_BY_MODEL_PREFIX == {
            "gemini-4": 0.014,
            "gemini-3": 0.014,
            "gemini-nano-banana": 0.014,
        }
        assert pricing.SEARCH_GROUNDING_COST_PER_PROMPT_BY_MODEL_PREFIX == {"gemini-2.5": 0.035}
        assert pricing.SEARCH_GROUNDING_COST_PER_PROMPT == 0.035

    def test_search_grounding_unit_is_picked_by_model_generation(self):
        pricing = _reload_pricing()
        cost = pricing.search_grounding_cost_for_model
        # Per query on Gemini 3.x, whatever the prompt count.
        assert cost("gemini-3.8-flash", 5, 1) == pytest.approx(0.07)
        assert cost("gemini-3.1-flash-image", 2, 1) == pytest.approx(0.028)
        # Gemini 4 shares the rate ("shared across all Gemini 3 and newer models").
        assert cost("gemini-4-argon", 3, 1) == pytest.approx(0.042)
        assert cost("gemini-4-neon", 3, 1) == pytest.approx(0.042)
        assert cost("gemini-4-hydrogen", 3, 1) == pytest.approx(0.042)
        # Nano Banana 3 and 2.1 share the Gemini 3.x per-query rate.
        assert cost("gemini-nano-banana-3", 2, 1) == pytest.approx(0.028)
        assert cost("gemini-nano-banana-2.1", 2, 1) == pytest.approx(0.028)
        # Per grounded prompt on Gemini 2.5, whatever the query count.
        assert cost("gemini-2.5-pro", 5, 1) == pytest.approx(0.035)
        assert cost("gemini-2.5-flash", 5, 0) == 0.0
        # Ids matching no prefix bill the per-prompt fallback.
        assert cost("some-unknown-model", 5, 2) == pytest.approx(0.07)
        # Negative counts never refund.
        assert cost("gemini-3.8-flash", -1, 1) == 0.0
        assert cost("gemini-2.5-flash", 1, -1) == 0.0

    def test_fallback_constants(self):
        pricing = _reload_pricing()
        assert pricing.UNKNOWN_CHAT_MODEL_PRICING == (2.0, 12.0)
        assert pricing.UNKNOWN_IMAGE_MODEL_INPUT_RATE == 0.50
        assert pricing.UNKNOWN_IMAGE_PER_IMAGE == 0.067
        assert pricing.UNKNOWN_VIDEO_PER_SECOND == 0.35
        assert pricing.UNKNOWN_VIDEO_TOKEN_PER_MILLION == 17.50
        assert pricing.UNKNOWN_VIDEO_TOKEN_INPUT_PER_MILLION == 1.50
        assert pricing.UNKNOWN_VIDEO_TOKEN_TEXT_OUTPUT_PER_MILLION == 9.00
        assert pricing.UNKNOWN_TTS_MODEL_PRICING == (0.50, 10.00)

    def test_routed_omni_1_1_row_bills_at_the_1_2_rates(self):
        """Google routes gemini-omni-1.1-flash to gemini-omni-1.2-flash and bills it at
        the 1.2 rates: $1.50 input, $9.00 (text) and $12.00 (video) output per 1M."""
        pricing = _reload_pricing()
        assert pricing.VIDEO_TOKEN_PRICING["gemini-omni-1.1-flash"] == 12.00
        assert pricing.VIDEO_TOKEN_INPUT_PRICING["gemini-omni-1.1-flash"] == 1.50
        assert pricing.VIDEO_TOKEN_TEXT_OUTPUT_PRICING["gemini-omni-1.1-flash"] == 9.00

    def test_omni_12_row_bills_video_at_12_per_million(self):
        pricing = _reload_pricing()
        assert pricing.VIDEO_TOKEN_PRICING["gemini-omni-1.2-flash"] == 12.00
        assert pricing.VIDEO_TOKEN_INPUT_PRICING["gemini-omni-1.2-flash"] == 1.50
        assert pricing.VIDEO_TOKEN_TEXT_OUTPUT_PRICING["gemini-omni-1.2-flash"] == 9.00

    def test_video_tokenized_fallback_is_declared_in_yaml(self):
        """pricing.py read a fallbacks key the yaml never declared; the code default hid it."""
        pricing = _reload_pricing()
        declared = pricing._FALLBACKS.get("unknown_video_tokenized_model") or {}
        assert declared.get("video_output_per_million") == 17.50

    def test_env_var_override_path(self, monkeypatch, tmp_path: Path):
        custom_yaml = tmp_path / "custom-pricing.yaml"
        custom_yaml.write_text(
            textwrap.dedent(
                """
                models:
                  custom-gemini: { input_per_million: 1.0, output_per_million: 5.0, cached_input_per_million: 0.1 }
                  custom-gemini-uncached: { input_per_million: 2.0, output_per_million: 6.0 }
                image_generation:
                  custom-imagen:
                    input_per_million: 0.0
                    per_image_by_size: { default: 0.10 }
                video_generation:
                  custom-veo:
                    per_second_by_resolution: { default: 0.5 }
                text_to_speech:
                  custom-tts: { input_per_million: 0.2, output_per_million: 2.0 }
                music_generation:
                  custom-lyria: { per_song: 0.02 }
                  custom-lyria-stream: { per_song: null }
                tools:
                  google_maps_grounding:
                    per_request_by_model_prefix: { custom-gemini: 0.01 }
                    per_request: 0.05
                  google_search_grounding:
                    per_query_by_model_prefix: { custom: 0.002 }
                    per_prompt_by_model_prefix: { custom-gemini: 0.03 }
                    per_prompt: 0.04
                fallbacks:
                  unknown_chat_model: { input_per_million: 9.9, output_per_million: 99.0 }
                """
            ).strip()
        )
        monkeypatch.setenv("GEMINI_PRICING_PATH", str(custom_yaml))

        pricing = _reload_pricing()

        assert pricing.MODEL_PRICING == {
            "custom-gemini": (1.0, 5.0),
            "custom-gemini-uncached": (2.0, 6.0),
        }
        # A row without cached_input_per_million is left out, not defaulted.
        assert pricing.CACHED_INPUT_PRICING == {"custom-gemini": 0.1}
        input_rate, size_prices = pricing.IMAGE_PRICING["custom-imagen"]
        assert input_rate == 0.0
        assert size_prices[None] == 0.10
        assert pricing.VIDEO_PRICING == {"custom-veo": {"default": 0.5}}
        assert pricing.MUSIC_PRICING == {"custom-lyria": 0.02, "custom-lyria-stream": None}
        assert pricing.MAPS_GROUNDING_COST_BY_MODEL_PREFIX == {"custom-gemini": 0.01}
        assert pricing.MAPS_GROUNDING_COST_PER_REQUEST == 0.05
        assert pricing.maps_grounding_cost_for_model("custom-gemini-uncached") == 0.01
        assert pricing.maps_grounding_cost_for_model("other") == 0.05
        # The longest prefix across both search maps picks the unit.
        assert pricing.search_grounding_cost_for_model("custom-gemini-x", 3, 1) == 0.03
        assert pricing.search_grounding_cost_for_model("custom-veo", 3, 1) == pytest.approx(0.006)
        assert pricing.search_grounding_cost_for_model("other", 3, 2) == pytest.approx(0.08)
        assert pricing.UNKNOWN_CHAT_MODEL_PRICING == (9.9, 99.0)
