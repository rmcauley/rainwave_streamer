# Copy to config.py (gitignored) and fill in real values.
# All values below are placeholders.

# Rainwave backend: station N's HTTP API listens on backend_port + N.
backend_port = 20000

# Memcached, used for sharing streamer status with the rest of Rainwave.
memcache_host = "127.0.0.1"
memcache_port = 11211
memcache_connect_timeout = 2.0  # seconds
memcache_timeout = 2.0  # seconds

# Keyed by Rainwave station ID. `stream_filename` is the Icecast mount name
# without extension; the streamer publishes /<stream_filename>.mp3 and
# /<stream_filename>.ogg.
stations = {
    1: {
        "name": "Example Station",
        "description": "Description shown by Icecast.",
        "stream_filename": "example",
    },
}

# Icecast relays. The streamer currently uses the first entry, on port 8000.
relays = {
    "Example Relay": {
        "ip_address": "192.0.2.1",
        "source_password": "change-me",
    },
}
