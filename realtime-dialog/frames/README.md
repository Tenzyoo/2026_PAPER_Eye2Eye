# frames/ — Runtime Frame Cache

`LiveAPI.py` writes the latest first-person frame received over WebSocket to
`stream_00000.jpg` in this directory (only the newest frame is kept).

This is a runtime cache: the directory fills automatically once the system is
running. Nothing here is part of the source release.
