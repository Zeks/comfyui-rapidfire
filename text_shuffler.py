import random


class TextShuffler:
    """Splits text on a separator, shuffles the tokens using a seed, and rejoins them in the same format."""

    CATEGORY = "rapidfire"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "The input text, e.g. a prompt or list of tags."}),
                "separator": ("STRING", {"default": ", ", "tooltip": "The separator to split on and rejoin with."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed used to shuffle the tokens. Same seed = same order."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("Shuffled text",)
    FUNCTION = "shuffle"

    def shuffle(self, text, separator, seed):
        tokens = text.split(separator)
        random.Random(seed).shuffle(tokens)
        return (separator.join(tokens),)
