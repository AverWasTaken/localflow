import unittest

from localflow.vocabfix import fix_vocabulary


class VocabFixTests(unittest.TestCase):
    def test_repairs_bench_mishearings(self):
        for heard in ("CavirNets", "KabirNet's", "KabirNet’s"):
            with self.subTest(heard=heard):
                self.assertEqual(fix_vocabulary(f"We need {heard} today.", ["Kubernetes"]),
                                 "We need Kubernetes today.")

    def test_keeps_surrounding_punctuation(self):
        self.assertEqual(fix_vocabulary("Try (CavirNets), please.", ["Kubernetes"]),
                         "Try (Kubernetes), please.")

    def test_does_not_join_across_punctuation_or_line_breaks(self):
        for text in ("cuber, nettys", "cuber-nettys", "cuber\nnettys"):
            with self.subTest(text=text):
                self.assertEqual(fix_vocabulary(text, ["Kubernetes"]), text)

    def test_already_correct_transcript_keeps_case_and_spacing(self):
        text = "kubernetes, KUBERNETES, and sarah   lee"
        self.assertEqual(fix_vocabulary(text, ["Kubernetes", "Sarah Lee"]), text)

    def test_replacement_uses_dictionary_case(self):
        self.assertEqual(fix_vocabulary("cavirnets and CAVIRNETS", ["KubeRNetes"]),
                         "KubeRNetes and KubeRNetes")

    def test_correct_plural_and_possessive_keep_suffixes(self):
        text = "Grafanas, Grafana’s dashboard, and Kubernetes's cost estimate."
        self.assertEqual(fix_vocabulary(text, ["Grafana", "Kubernetes"]), text)

    def test_repairs_stem_and_preserves_inflection_when_needed(self):
        self.assertEqual(fix_vocabulary("Terrafurms and Terrafurm’s dashboard.", ["Terraform"]),
                         "Terraforms and Terraform’s dashboard.")
        self.assertEqual(fix_vocabulary("CavirNets’s release", ["Kubernetes"]), "Kubernetes’s release")

    def test_multiword_entry_requires_token_boundaries(self):
        text = "This riverbank is flooded. Walk along the riverbank, then meet Sarahlee."
        self.assertEqual(fix_vocabulary(text, ["River Bank", "Sarah Lee"]), text)
        self.assertEqual(fix_vocabulary("Meet Sareh Lee.", ["Sarah Lee"]), "Meet Sarah Lee.")
        self.assertEqual(fix_vocabulary("Take Rivar Bank Trail.", ["River Bank Trail"]), "Take River Bank Trail.")

    def test_keeps_split_words_that_can_be_literal(self):
        for text, term in (
            ("I type scripts for work. Type script three first.", "TypeScript"),
            ("We use direct mail to reach customers.", "DirectML"),
            ("Send the cover notes.", "Kubernetes"),
            ("She said terra firma.", "Terraform"),
            ("Try cuber nettys, please.", "Kubernetes"),
        ):
            with self.subTest(text=text):
                self.assertEqual(fix_vocabulary(text, [term]), text)

    def test_common_words_and_short_entries(self):
        text = "We pray, cut code, and check the marks and my cart."
        self.assertEqual(
            fix_vocabulary(text, ["Priya", "Marcus", "Mika", "CUDA", "Qwen", "Kart"]), text)
        text = "The clerk has shown braces and Marcos broke the crate. Flake, fella, ducker, dicker, caron."
        self.assertEqual(fix_vocabulary(
            text, ["Clark", "Shawn", "Bryce", "Marcus", "Blake", "Bella", "Docker", "Karen"]), text)
        self.assertEqual(fix_vocabulary("Daniel and Nichols", ["Danielle", "Nicholas"]), "Daniel and Nichols")

    def test_requires_close_spelling_even_with_equal_sound_key(self):
        text = "Kibreanoots are here."
        self.assertEqual(fix_vocabulary(text, ["Kubernetes"]), text)

    def test_does_not_cut_through_identifiers_or_contractions(self):
        text = "CavirNets2 CavirNets_api CavirNets'd éCavirNets -Wmissing-CavirNets"
        self.assertEqual(fix_vocabulary(text, ["Kubernetes"]), text)

    def test_exact_dictionary_entry_wins_over_sound_alike(self):
        self.assertEqual(fix_vocabulary("CavirNets", ["CavirNets", "Kubernetes"]), "CavirNets")

    def test_equal_distance_is_ambiguous_in_either_dictionary_order(self):
        for words in (["Calicoste", "Calacoste"], ["Calacoste", "Calicoste"]):
            with self.subTest(words=words):
                self.assertEqual(fix_vocabulary("Calecoste", words), "Calecoste")

    def test_prefers_longer_entry_when_both_windows_match(self):
        self.assertEqual(fix_vocabulary("Meet Sareh Lee Jenes.", ["Sarah Lee", "Sarah Lee Jones"]),
                         "Meet Sarah Lee Jones.")

    def test_empty_transcript_and_empty_dictionary(self):
        self.assertEqual(fix_vocabulary("", ["Kubernetes"]), "")
        self.assertEqual(fix_vocabulary("CavirNets", []), "CavirNets")

    def test_ignores_non_text_entries_in_hand_edited_config(self):
        self.assertEqual(fix_vocabulary("CavirNets", [1, None, "Kubernetes"]), "Kubernetes")




class _Cfg(dict):
    def get(self, k, d=None):
        return super().get(k, d)


class PipelineWiringTests(unittest.TestCase):
    """The dictation pipeline repairs Voz text before cleanup and keeps the original transcript as ``raw``."""

    def run_(self, engine, text="We moved the CavirNets cluster.", words=("Kubernetes",)):
        from types import SimpleNamespace

        import numpy as np

        from localflow.pipeline import Pipeline
        from localflow.stt import STTResult

        seen = []
        cfg = _Cfg({"cleanup.enabled": False, "insert.mode": "paste",
                    "dictionary": {"words": list(words), "replacements": {}}})
        res = STTResult(text=text, ms=1, engine=engine)
        stt = SimpleNamespace(transcribe=lambda *a, **k: res)
        cl = SimpleNamespace(clean=lambda t, s, w: (seen.append(t) or t, {"llm": False, "ms": 0, "reason": ""}))
        audio = (np.sin(np.arange(16000) / 5) * 0.3).astype("float32")
        r = Pipeline(cfg, stt, cl, None, lambda *a, **k: {}).process(audio, insert=False)
        return r, seen

    def test_voz_text_is_repaired_before_cleanup(self):
        r, seen = self.run_("voz")
        self.assertEqual(seen, ["We moved the Kubernetes cluster."])
        self.assertEqual(r["raw"], "We moved the CavirNets cluster.")

    def test_whisper_text_is_left_alone(self):
        _, seen = self.run_("")
        self.assertEqual(seen, ["We moved the CavirNets cluster."])

    def test_empty_dictionary_changes_nothing(self):
        _, seen = self.run_("voz", words=())
        self.assertEqual(seen, ["We moved the CavirNets cluster."])


if __name__ == "__main__":
    unittest.main()
