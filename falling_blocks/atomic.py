"""Atomic publication that tolerates short-lived Windows file handles."""

from time import sleep


def replace(temporary, destination):
    for attempt in range(8):
        try:
            temporary.replace(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            sleep(.05 * (attempt + 1))
