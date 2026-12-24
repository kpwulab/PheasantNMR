"""Loading files that may come from somebody else's project folder (a download, a shared archive): nothing here can run code from the file."""
import io
import pickle

_OK = {
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "complex"), ("builtins", "slice"),
    ("collections", "OrderedDict"),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError("this file wants %s.%s: only plain data and numpy arrays are accepted" % (module, name))


def load_pickle(fh_or_bytes):
    """pickle.load that accepts plain data (dict, list, tuple, str, numbers, bytes) and numpy arrays only"""
    fh = io.BytesIO(fh_or_bytes) if isinstance(fh_or_bytes, (bytes, bytearray)) else fh_or_bytes
    return _Restricted(fh).load()
