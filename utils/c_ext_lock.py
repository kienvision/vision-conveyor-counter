import threading

# HIK SDK (MV_CC_GetOneFrameTimeout) and PyTorch (model.track/preprocess)
# both call into C extensions that allocate from the Windows heap. Running
# them concurrently on this machine causes STATUS_HEAP_CORRUPTION (0xc0000374).
# This lock serialises all such calls so only one C extension runs at a time.
c_ext_lock = threading.Lock()
