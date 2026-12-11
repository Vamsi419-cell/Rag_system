
import logging

import redis

from app.config.settings import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_PASSWORD,
    REDIS_TLS,
)

logger = logging.getLogger(__name__)

#creating redis client 
def get_redis_client() -> redis.Redis:
    """Create a Redis client using application settings."""

    if not REDIS_HOST:
        raise ValueError(
            "REDIS_HOST is not configured. "
            "Set it before starting the Redis worker."
        )

    client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        password=REDIS_PASSWORD or None,
        ssl=REDIS_TLS,
        decode_responses=True,
        socket_connect_timeout=5, #time to connect to redis 
        socket_timeout=10,#time to wait for response from redis
        health_check_interval=30, #time to wait before checking if redis is alive
    )

    return client
