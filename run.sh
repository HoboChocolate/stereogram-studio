#!/usr/bin/env bash
# Launch Stereogram Studio, creating the virtual environment on first run.
set -e
cd "$(dirname "$0")"

# Qt 6.5+ needs this one system library; it is not pip-installable.
# Only complain if we can actually check -- never block on a missing ldconfig.
LDCONFIG=""
command -v ldconfig >/dev/null 2>&1 && LDCONFIG=ldconfig
[ -z "$LDCONFIG" ] && [ -x /sbin/ldconfig ] && LDCONFIG=/sbin/ldconfig
if [ -n "$LDCONFIG" ] && ! "$LDCONFIG" -p 2>/dev/null | grep -q 'libxcb-cursor\.so\.0'; then
  echo "Qt needs a system library that isn't installed yet. Run:"
  echo
  echo "    sudo apt install libxcb-cursor0"
  echo
  echo "then start this again."
  exit 1
fi

# Cinnamon normally tells Qt to load the GTK platform theme, which pulls GTK's
# own event loop and GL initialisation into this Qt6 process. That combination
# is a known source of hard hangs around file dialogs. Set
# STEREOSTUDIO_KEEP_THEME=1 to leave your system setting alone.
if [ "${STEREOSTUDIO_KEEP_THEME:-}" != "1" ]; then
  export QT_QPA_PLATFORMTHEME=
fi

if [ ! -d .venv ]; then
  echo "First run: setting up a virtual environment (this takes a minute)…"
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip -q
fi

# The GUI-enabled opencv wheel fights PySide6 over the Qt platform plugin, so
# make sure only the headless build is present.
if ./.venv/bin/pip show opencv-python >/dev/null 2>&1; then
  echo "Replacing opencv-python with the headless build (they clash over Qt)…"
  ./.venv/bin/pip uninstall -y -q opencv-python
fi
./.venv/bin/pip install -q -r requirements.txt

exec ./.venv/bin/python -m app.main "$@"
