class TextConcat:
    """Concatenates 6 string inputs using a separator. Empty inputs are skipped."""

    CATEGORY = "rapidfire"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "separator": ("STRING", {"default": ", ", "tooltip": "The separator to place between the inputs."}),
                "text1": ("STRING", {"default": "", "multiline": True, "tooltip": "First text input."}),
                "text2": ("STRING", {"default": "", "multiline": True, "tooltip": "Second text input."}),
                "text3": ("STRING", {"default": "", "multiline": True, "tooltip": "Third text input."}),
                "text4": ("STRING", {"default": "", "multiline": True, "tooltip": "Fourth text input."}),
                "text5": ("STRING", {"default": "", "multiline": True, "tooltip": "Fifth text input."}),
                "text6": ("STRING", {"default": "", "multiline": True, "tooltip": "Sixth text input."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("Concatenated text",)
    FUNCTION = "concat"

    def concat(self, separator, text1, text2, text3, text4, text5, text6):
        parts = [p for p in (text1, text2, text3, text4, text5, text6) if p and p.strip()]
        return (separator.join(parts),)
