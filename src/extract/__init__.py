"""Extract layer. Each data source is an independent module exposing `update()`."""
from . import dgcis, eia, epdk, gacc, jodi

SOURCES = {
    "jodi": jodi.update,
    "eia": eia.update,
    "epdk": epdk.update,
    "dgcis": dgcis.update,
    "gacc": gacc.update,
}
