"""Read explicit plotting tables, not executable pickle files."""
import gzip
import io
import json
import os
import pandas as pd

_cached = None


def load_inputs():
    global _cached
    if _cached is not None:
        return _cached
    with gzip.open(os.environ['THESIS_PLOT_INPUTS'], 'rt', encoding='utf-8') as stream:
        payload = json.load(stream)

    def restore(value):
        if isinstance(value, dict) and value.get('_type') == 'dataframe':
            return pd.read_json(io.StringIO(value['json']), orient='split', convert_dates=False, precise_float=True)
        if isinstance(value, dict):
            return {k: restore(v) for k, v in value.items()}
        return value

    _cached = restore(payload)
    return _cached
