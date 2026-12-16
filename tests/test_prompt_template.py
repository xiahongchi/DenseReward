import unittest

from densereward.prompt_template import REWARD_TOKENS, build_prompt


class PromptTemplateTest(unittest.TestCase):
    def test_causal_reward_token_positions(self):
        generation_prompt = "A small red robot walks through fog."
        rendered = build_prompt(
            generation_prompt,
            ["VQ", "MQ", "TA"],
            "detailed_special",
        )
        marker = rendered.index(f"Textual prompt - {generation_prompt}")
        self.assertLess(rendered.index(REWARD_TOKENS[0]), marker)
        self.assertLess(rendered.index(REWARD_TOKENS[1]), marker)
        self.assertGreater(rendered.index(REWARD_TOKENS[2]), marker)
        for token in REWARD_TOKENS:
            self.assertEqual(rendered.count(token), 1)

    def test_reserved_tokens_rejected_in_generation_prompt(self):
        with self.assertRaises(ValueError):
            build_prompt("bad <|TA_reward|> prompt", ["VQ", "MQ", "TA"], "detailed_special")


if __name__ == "__main__":
    unittest.main()
