"""Deterministic text fixes in localflow/textproc.py: leftover hesitations after the LLM, spoken "slash <command>",
replacement casing and the fallback cleaner's set phrases. No model, no Qt.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_textproc -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow.textproc import apply_replacements, regex_clean, slash_commands, strip_hesitations  # noqa: E402


class Hesitations(unittest.TestCase):
    def test_sentence_start_takes_the_capital(self):
        self.assertEqual(strip_hesitations("Um, the build is green now."), "The build is green now.")
        self.assertEqual(strip_hesitations("It works. Uh, mostly. Hmm, I think so."), "It works. Mostly. I think so.")

    def test_lowercase_styles_stay_lowercase(self):
        self.assertEqual(strip_hesitations("um so the bus is late again"), "so the bus is late again")

    def test_mid_sentence_commas(self):
        self.assertEqual(strip_hesitations("We could, um, push it to Friday."), "We could push it to Friday.")
        self.assertEqual(strip_hesitations("We could um push it to Friday."), "We could push it to Friday.")
        self.assertEqual(strip_hesitations("We could um, push it to Friday."), "We could push it to Friday.")
        self.assertEqual(strip_hesitations("So, uh... what do you want for lunch?"), "So what do you want for lunch?")

    def test_before_closing_punctuation(self):
        self.assertEqual(strip_hesitations("Let me grab my keys um."), "Let me grab my keys.")
        self.assertEqual(strip_hesitations("Let me grab my keys um. Then we go."), "Let me grab my keys. Then we go.")

    def test_two_in_a_row_at_the_start(self):
        self.assertEqual(strip_hesitations("Uh, uh, I think so."), "I think so.")

    def test_a_sentence_of_its_own(self):
        self.assertEqual(strip_hesitations("Um. Okay, that works for me."), "Okay, that works for me.")
        self.assertEqual(strip_hesitations("Hmm? What do you mean by that?"), "What do you mean by that?")

    def test_er_only_as_a_sound(self):
        self.assertEqual(strip_hesitations("Er, I think it is fine."), "I think it is fine.")
        self.assertEqual(strip_hesitations("Er kommt morgen und bleibt."), "Er kommt morgen und bleibt.")

    def test_after_an_opening_quote(self):
        self.assertEqual(strip_hesitations('She said "Uh, fine" and left the room.'),
                         'She said "Fine" and left the room.')

    def test_whole_words_only(self):
        for text in ("The UMKM grant and my umbrella are both here.", "Uh-oh, that is not good at all.",
                     "The ummah and the hummus are on the list."):
            self.assertEqual(strip_hesitations(text), text)

    def test_acronyms_stay(self):
        self.assertEqual(strip_hesitations("We trained an HMM for this."), "We trained an HMM for this.")
        self.assertEqual(strip_hesitations("Hmm, the HMM still works."), "The HMM still works.")
        self.assertEqual(strip_hesitations("UH is a big school and it is old."), "UH is a big school and it is old.")

    def test_other_fillers_are_not_touched(self):
        text = "You know, I mean, it was like really big."
        self.assertEqual(strip_hesitations(text), text)

    def test_nothing_left_keeps_the_text(self):
        for text in ("Um.", "uh", "Hmm?"):
            self.assertEqual(strip_hesitations(text), text)

    def test_um_as_a_real_word(self):
        for text in ("Eu tenho um carro novo e uma bicicleta.", "Wir treffen uns um drei Uhr im Büro."):
            self.assertEqual(strip_hesitations(text), text)


class SlashCommands(unittest.TestCase):
    def test_spoken_command_names(self):
        self.assertEqual(slash_commands("We should add a slash feedback command."), "We should add a /feedback command.")
        self.assertEqual(slash_commands("Players can just slash vote and it counts."),
                         "Players can just /vote and it counts.")
        self.assertEqual(slash_commands("Type slash help in the chat."), "Type /help in the chat.")
        self.assertEqual(slash_commands("Slash restart fixed it."), "/restart fixed it.")
        self.assertEqual(slash_commands("Did the slash ban thing work?"), "Did the /ban thing work?")

    def test_slash_as_a_word_or_separator_stays(self):
        for text in ("Register those as the slash command.", "Press the slash key twice.", "Put a slash here.",
                     "Use and slash or in the form.", "It is a design slash build role.",
                     "The path is slash home slash me.", "End it with a slash.", "Ask his slash her manager.",
                     "Bring your slash my charger.", "With slash without ice?", "A do slash don't list.",
                     "We ran a slash b test.", "She writes slash fiction."):
            self.assertEqual(slash_commands(text), text)

    def test_trailing_slash_the_model_added_is_removed(self):
        raw = "is the slash feedback thing working"
        self.assertEqual(slash_commands("Is the /feedback/ thing working?", raw), "Is the /feedback thing working?")
        self.assertEqual(slash_commands("Is the /feedback/, thing working?", raw), "Is the /feedback, thing working?")

    def test_real_paths_keep_their_slash(self):
        self.assertEqual(slash_commands("Copy it to /tmp/ first.", "copy it to slash tmp slash first"),
                         "Copy it to /tmp/ first.")
        self.assertEqual(slash_commands("Copy it to /tmp/ first.", "copy it to tmp first"), "Copy it to /tmp/ first.")

    def test_fallback_cleaner(self):
        self.assertEqual(regex_clean("just run slash deploy after lunch"), "Just run /deploy after lunch.")


class Replacements(unittest.TestCase):
    RULES = {"kitty": "kiti"}

    def test_capitalized_match_capitalizes_a_lowercase_target(self):
        self.assertEqual(apply_replacements("Kitty is on the desk.", self.RULES), "Kiti is on the desk.")
        self.assertEqual(apply_replacements("I fed it. Kitty ate.", self.RULES), "I fed it. Kiti ate.")

    def test_lowercase_match_stays_lowercase(self):
        self.assertEqual(apply_replacements("feed kitty now", self.RULES), "feed kiti now")

    def test_targets_with_their_own_casing_are_kept(self):
        self.assertEqual(apply_replacements("Mac is fast, mac is fast", {"mac": "macOS"}), "macOS is fast, macOS is fast")
        self.assertEqual(apply_replacements("Ok then", {"ok": "OK"}), "OK then")

    def test_all_caps_match_and_capitalized_rules_keep_the_target(self):
        self.assertEqual(apply_replacements("The KITTY box", self.RULES), "The kiti box")
        self.assertEqual(apply_replacements("Gitlab and gitlab", {"Gitlab": "gitlab"}), "gitlab and gitlab")


class FallbackFillers(unittest.TestCase):
    def test_set_phrases_are_kept(self):
        self.assertEqual(regex_clean("do you see what i mean"), "Do you see what I mean.")
        self.assertEqual(regex_clean("you know what we should do"), "You know what we should do.")
        self.assertEqual(regex_clean("do you know how this works"), "Do you know how this works.")
        self.assertEqual(regex_clean("i mean it this time"), "I mean it this time.")
        self.assertEqual(regex_clean("that was fun, you know?"), "That was fun, you know?")

    def test_fillers_still_go(self):
        self.assertEqual(regex_clean("um i mean we can go"), "We can go.")
        self.assertEqual(regex_clean("it was you know pretty fun"), "It was pretty fun.")
        self.assertEqual(regex_clean("you know, the printer broke"), "The printer broke.")


if __name__ == "__main__":
    unittest.main()
