import folder_paths


class ModelSelector:
    """Selects a checkpoint name without loading it. Outputs the model name as a string."""

    CATEGORY = "rapidfire"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"), {"tooltip": "The name of the checkpoint (model) to select."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("Model name",)
    FUNCTION = "select_model"

    def select_model(self, ckpt_name):
        if isinstance(ckpt_name, list):
            ckpt_name = ckpt_name[0]
        return (ckpt_name,)
