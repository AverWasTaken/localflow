"""The sounds-like dictionary step (Parakeet): hits, near misses that must stay untouched, and its speed."""
import os
import sys
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localflow import soundslike  # noqa: E402
from localflow.soundslike import correct, phonetic_key  # noqa: E402

WORDS = ["Kubernetes", "Jacob", "Postgres", "LocalFlow", "Anthropic", "Qwen", "Mattia"]


class PhoneticKey(unittest.TestCase):
    def test_same_sound_same_key(self):
        self.assertEqual(phonetic_key("jay cub"), phonetic_key("Jacob"))
        self.assertEqual(phonetic_key("postgrass"), phonetic_key("Postgres"))
        self.assertEqual(phonetic_key("Philip"), phonetic_key("Filip"))
        self.assertEqual(phonetic_key("knight"), phonetic_key("night"))

    def test_different_sound_different_key(self):
        self.assertNotEqual(phonetic_key("jacket"), phonetic_key("Jacob"))
        self.assertNotEqual(phonetic_key("cooper"), phonetic_key("Kubernetes"))
        self.assertEqual(phonetic_key(""), "")


class Hits(unittest.TestCase):
    def test_two_words_that_sound_like_a_name(self):
        self.assertEqual(correct("I talked to jay cub yesterday.", WORDS), "I talked to Jacob yesterday.")

    def test_misheard_term_across_two_words(self):
        self.assertEqual(correct("we deploy it on cooper netties today", WORDS), "we deploy it on Kubernetes today")

    def test_single_misspelled_word(self):
        self.assertEqual(correct("the kubernetis cluster is down", WORDS), "the Kubernetes cluster is down")

    def test_split_word_is_joined(self):
        self.assertEqual(correct("Back up the post gres database.", WORDS), "Back up the Postgres database.")
        self.assertEqual(correct("Open local flow settings", WORDS), "Open LocalFlow settings")

    def test_common_words_need_an_exact_sound_and_a_name(self):
        self.assertEqual(correct("move it to post grass", WORDS), "move it to Postgres")

    def test_only_the_span_changes_and_punctuation_stays(self):
        self.assertEqual(correct("Ask jay cub, then call me.", WORDS), "Ask Jacob, then call me.")
        self.assertEqual(correct("(cooper netties)", WORDS), "(Kubernetes)")

    def test_possessive_kept(self):
        self.assertEqual(correct("That is jay cub's laptop", WORDS), "That is Jacob's laptop")

    def test_hyphen_joins_words(self):
        self.assertEqual(correct("the cooper-netties pods", WORDS), "the Kubernetes pods")


class NearMisses(unittest.TestCase):
    def test_everyday_words_stay(self):
        for text in ("I took a cab to the club.", "The cub was cute.", "Jake has a jacket.",
                     "Post the letter at the post office.", "Pay in cash.", "The cooper family came over.",
                     "Jay said yes.", "The local news was boring.", "Keep the flow going."):
            with self.subTest(text=text):
                self.assertEqual(correct(text, WORDS + ["Kash"]), text)

    def test_close_but_not_close_enough(self):
        for text in ("I bought a jacket.", "Coburn is a town.", "The cubes are blue.", "governance matters",
                     "the jacuzzi is warm", "Jacobsen called."):
            with self.subTest(text=text):
                self.assertEqual(correct(text, WORDS), text)

    def test_right_spelling_and_case_only_differences_stay(self):
        self.assertEqual(correct("Jacob and Kubernetes are fine.", WORDS), "Jacob and Kubernetes are fine.")
        self.assertEqual(correct("jacob uses kubernetes", WORDS), "jacob uses kubernetes")

    def test_words_across_punctuation_are_not_joined(self):
        self.assertEqual(correct("I saw jay, cub.", WORDS), "I saw jay, cub.")

    def test_dictionary_entry_that_is_a_common_word_is_never_matched_by_sound(self):
        self.assertEqual(correct("we need a spryng", ["Spring"]), "we need a spryng")
        self.assertEqual(correct("spr ing boot", ["Spring"]), "Spring boot")     # but split words are joined

    def test_no_dictionary_or_no_text(self):
        self.assertEqual(correct("jay cub", []), "jay cub")
        self.assertEqual(correct("", WORDS), "")
        self.assertEqual(correct("   ", WORDS), "   ")
        self.assertEqual(correct("123 456", WORDS), "123 456")


class EngineGate(unittest.TestCase):
    def test_runs_only_for_parakeet(self):
        text = "call jay cub"
        self.assertEqual(soundslike.apply_for(SimpleNamespace(engine="parakeet"), text, WORDS), "call Jacob")
        self.assertEqual(soundslike.apply_for(SimpleNamespace(engine="whisper"), text, WORDS), text)
        self.assertEqual(soundslike.apply_for(SimpleNamespace(), text, WORDS), text)

    def test_changes_are_logged_at_debug_only(self):
        with self.assertLogs("localflow.soundslike", level="DEBUG") as cm:
            correct("call jay cub", WORDS)
        self.assertTrue(all(r.levelname == "DEBUG" for r in cm.records))
        self.assertIn("Jacob", cm.output[0])


class Speed(unittest.TestCase):
    def test_normal_dictation_under_5_ms(self):
        words = WORDS + ["Visual Studio Code", "ChatGPT", "PyTorch", "Grafana", "Prometheus", "Terraform", "Ansible",
                         "Jenkins", "Svelte", "Django", "FastAPI", "Redis", "Kafka", "Elasticsearch", "Nginx",
                         "Supabase", "Vercel", "Figma", "Notion", "Linear", "Jira", "Confluence", "Zendesk",
                         "Siobhan", "Aoife", "Niamh", "Saoirse", "Tadhg", "Oisin", "Ciaran", "Padraig", "Eoin",
                         "Dmitri", "Xiaoming", "Nguyen", "Okonkwo", "Wojciech", "Przemek", "Krzysztof", "Leo"]
        text = ("So I talked to jay cub this morning about the cooper netties migration and he said we should back "
                "up the post gres database first, then move the staging cluster over on Thursday after lunch, and "
                "if anything breaks we roll back and write it down in the notes for the team meeting next week.")
        correct(text, words)                       # builds the matcher once (cached per dictionary)
        best = min(self._time(text, words) for _ in range(7))
        self.assertLess(best, 0.005, f"{best * 1000:.2f} ms")

    @staticmethod
    def _time(text, words):
        soundslike.phonetic_key.cache_clear()      # no help from earlier runs
        t = time.perf_counter()
        correct(text, words)
        return time.perf_counter() - t


if __name__ == "__main__":
    unittest.main()
