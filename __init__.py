import os

from .datastasher import CsvWriterNode
from .stringhasher import StringHasher
from .dataloader import ImmatureImageDataLoader
from .imagecounter import ImmatureImageCounter
from .cached_checkpoint import CachedCheckpoint
from .model_selector import ModelSelector
from .text_shuffler import TextShuffler
from .text_concat import TextConcat
from .escapedfind import BracketEscaper
from .girlselector import RandomCharacterSelector
from .schedulerselector import *
from .rapidstringiterator import RapidStringIterator
from .advancedksampler import *
from .multimodelcheckpointiterator import *
from .multimodelcheckpointiteratorfirst import MultiModelCheckpointIteratorFirst

from .danbooru import Ranbooru
from .csv_prompt.csv_prompt_builder import CSVPromptBuilder
from .random_weighted_artists.random_weighted_artists import RandomWeightedArtists
from .danbooru_parquet.danbooru_parquet_node import DanbooruParquetRandomPost


WEB_DIRECTORY = "./web"

# A dictionary that contains all nodes you want to export with their names
NODE_CLASS_MAPPINGS = {
    "CsvWriterNode": CsvWriterNode,
    "StringHasher": StringHasher,
    "RapidStringIterator": RapidStringIterator,
    "ImmatureImageDataLoader": ImmatureImageDataLoader,
    "ImmatureImageCounter": ImmatureImageCounter,
    "CachedCheckpoint": CachedCheckpoint,
    "ModelSelector": ModelSelector,
    "TextShuffler": TextShuffler,
    "TextConcat": TextConcat,
    "BracketEscaper": BracketEscaper,
    "RandomCharacterSelector": RandomCharacterSelector,
    "RapidSchedulerSelector": RapidSchedulerSelector,
    "RapidSchedulerCombo": RapidSchedulerCombo,
    "Ranbooru": Ranbooru,
    "MultiModelAdvancedKsampler": MultiModelAdvancedKsampler,
    "MultiModelCheckpointIterator": MultiModelCheckpointIterator,
    "MultiModelPromptSaver": MultiModelPromptSaver,
    "MultiModelCheckpointIteratorFirst": MultiModelCheckpointIteratorFirst,
    "CSVPromptBuilder": CSVPromptBuilder,
    "RandomWeightedArtists": RandomWeightedArtists,
    "DanbooruParquetRandomPost": DanbooruParquetRandomPost,

}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "CsvWriterNode": "CSV Writer",
    "StringHasher": "StringHasher",
    "RapidStringIterator": "RapidStringIterator",
    "ImmatureImageDataLoader": "Immature Image Data Loader",
    "ImmatureImageCounter": "Immature Image Counter",
    "CachedCheckpoint": "Cached Checkpoint",
    "ModelSelector": "Model Selector",
    "TextShuffler": "Text Shuffler",
    "TextConcat": "Text Concat",
    "BracketEscaper": "Bracket Escaper",
    "RapidSchedulerSelector": "Scheduler Selector",
    "RapidSchedulerCombo": "Rapid Scheduler Combo",
    "Ranbooru": "Danbooru",
    "MultiModelAdvancedKsampler": "MultiModelAdvancedKsampler",
    "MultiModelCheckpointIterator": "MultiModelCheckpointIterator",
    "MultiModelCheckpointIteratorFirst": "MultiModelCheckpointIteratorFirst",
    "MultiModelPromptSaver": "MultiModelPromptSaver",
    "CSVPromptBuilder": "CSV Prompt Builder",
    "RandomWeightedArtists": "Random Weighted Artists",
    "DanbooruParquetRandomPost": "Danbooru Parquet → Random Post",
}

__all__ = NODE_CLASS_MAPPINGS


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]



