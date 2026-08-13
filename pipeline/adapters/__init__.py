from .fred import FredAdapter
from .french import FrenchAdapter
from .shiller import ShillerAdapter
from .yahoo import YahooAdapter

ADAPTERS = {
    "fred": FredAdapter,
    "yahoo": YahooAdapter,
    "french": FrenchAdapter,
    "shiller": ShillerAdapter,
}
