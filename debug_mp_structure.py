import pkgutil
import mediapipe
import sys

print(f"MediaPipe Version: {mediapipe.__version__}")
print(f"MediaPipe Location: {mediapipe.__file__}")

print("\n--- Submodules of mediapipe ---")
for importer, modname, ispkg in pkgutil.iter_modules(mediapipe.__path__):
    print(f"Found submodule: {modname}")

try:
    import mediapipe.python
    print("\n--- Submodules of mediapipe.python ---")
    for importer, modname, ispkg in pkgutil.iter_modules(mediapipe.python.__path__):
        print(f"Found submodule: {modname}")
except ImportError as e:
    print(f"\nCould not import mediapipe.python: {e}")

try:
    import mediapipe.tasks
    print("\nImported mediapipe.tasks successfully")
except ImportError:
    print("\nCould not import mediapipe.tasks")
