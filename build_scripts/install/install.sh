#!/bin/bash

# PiKaraoke One-Line Installer
# Supports macOS (Homebrew) and Linux (apt-get, pacman)

set -e
set -o pipefail

# This fork (native mic passthrough) is not on PyPI, so install it from GitHub.
# A source archive rather than git+https: uv needs git for that.
PACKAGE_SOURCE="pikaraoke @ https://github.com/configure-ng/pikaraoke/archive/refs/heads/master.zip"

# Handle flags
CONFIRM="y"
LOCAL="n"
AI="ask"
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -y|--yes) CONFIRM="n" ;;
        -l|--local) LOCAL="y" ;; # this installs pikaraoke from local source
        --ai) AI="y" ;; # also install the AI add-on (karaoke tracks, note charts)
        --no-ai) AI="n" ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Detect OS
OS_TYPE="$(uname -s)"
echo "--- PiKaraoke Installer ---"
echo "Detected OS: $OS_TYPE"

# Determine packages to install
PKGS_TO_INSTALL=()
DISPLAY_PKGS=()

if [ "$OS_TYPE" == "Darwin" ] && ! command -v brew &> /dev/null; then DISPLAY_PKGS+=("Homebrew"); fi

if ! command -v ffmpeg &> /dev/null; then
    if [ "$OS_TYPE" == "Darwin" ]; then
        PKGS_TO_INSTALL+=("ffmpeg-full"); DISPLAY_PKGS+=("ffmpeg")
    else
        PKGS_TO_INSTALL+=("ffmpeg"); DISPLAY_PKGS+=("ffmpeg")
    fi
fi

# pactl is needed for mic loopback on Linux (works with PipeWire too). Debian
# ships it as pulseaudio-utils, Arch as libpulse.
if [ "$OS_TYPE" == "Linux" ] && ! command -v pactl &> /dev/null; then
    if command -v pacman &> /dev/null; then
        PKGS_TO_INSTALL+=("libpulse"); DISPLAY_PKGS+=("libpulse")
    else
        PKGS_TO_INSTALL+=("pulseaudio-utils"); DISPLAY_PKGS+=("pulseaudio-utils")
    fi
fi

SKIP_UV=0
if command -v uv &> /dev/null; then
    SKIP_UV=1
else
    PKGS_TO_INSTALL+=("uv"); DISPLAY_PKGS+=("uv")
fi

SKIP_DENO=0
if command -v node &> /dev/null || command -v deno &> /dev/null; then
    SKIP_DENO=1
else
    DISPLAY_PKGS+=("deno")
    if [ "$OS_TYPE" == "Darwin" ]; then PKGS_TO_INSTALL+=("deno"); fi
fi

DISPLAY_LIST=$(IFS=", "; echo "${DISPLAY_PKGS[*]}")
if [ -z "$DISPLAY_LIST" ]; then
    INSTALL_LIST="pikaraoke (via uv)"
else
    INSTALL_LIST="$DISPLAY_LIST, pikaraoke (via uv)"
fi

echo "The following packages will be installed/updated: $INSTALL_LIST"
if [ "$CONFIRM" == "y" ]; then
    read -p "Do you want to proceed? (y/n) " -r < /dev/tty
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Installation cancelled."
        exit 1
    fi
fi

# The AI add-on: the PyTorch models that take the singer out of songs, time
# their lyrics and turn their melody into notes to sing along to. Large, so it
# is asked for; an upgrade of an install that has it (or the note chart add-on
# it grew from) keeps it.
HAS_AI=0
if command -v uv &> /dev/null && [ -x "$(uv tool dir 2>/dev/null)/pikaraoke/bin/python" ] \
    && "$(uv tool dir)/pikaraoke/bin/python" -c "import torch" &> /dev/null; then
    HAS_AI=1
fi
if [ "$AI" == "ask" ]; then
    if [ $HAS_AI -eq 1 ]; then
        AI="y"
    elif [ "$CONFIRM" == "y" ]; then
        echo "The AI add-on makes karaoke tracks of ordinary songs (the singer taken out, the"
        echo "lyrics timed word by word) and draws each song's melody as notes to sing along to."
        echo "It downloads 3-15 GB (PyTorch and its models) and works best with an NVIDIA or AMD graphics card."
        read -p "Do you want to install the AI add-on? (y/n) " -r < /dev/tty
        if [[ $REPLY =~ ^[Yy]$ ]]; then AI="y"; else AI="n"; fi
        echo
    else
        AI="n"
    fi
fi

INSTALL_SHORTCUTS=0
if [ "$CONFIRM" == "y" ]; then
    read -p "Do you want to install desktop shortcuts? (y/n) " -r < /dev/tty
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        INSTALL_SHORTCUTS=1
    fi
    echo
else
    # In non-interactive mode, we default to skipping shortcuts to be safe
    # or we could default to 1 if we want them. Usually CI doesn't need shortcuts.
    INSTALL_SHORTCUTS=0
fi

if [ "$OS_TYPE" == "Darwin" ]; then
    # macOS
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Installing Homebrew..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        # Add brew to path for the current session
        if [[ $(uname -m) == "arm64" ]]; then
            eval "$(/opt/homebrew/bin/brew shellenv)"
        else
            eval "$(/usr/local/bin/brew shellenv)"
        fi
    fi

    if [ ${#PKGS_TO_INSTALL[@]} -gt 0 ]; then
        echo "Installing dependencies via Homebrew: ${PKGS_TO_INSTALL[*]}"
        brew install "${PKGS_TO_INSTALL[@]}"
    else
        echo "All core dependencies (FFmpeg, uv) are already installed."
    fi

    # link ffmpeg-full to path since it is keg-only
    if [[ " ${PKGS_TO_INSTALL[*]} " =~ " ffmpeg-full " ]] || ! command -v ffmpeg &> /dev/null; then
        brew link ffmpeg-full
    fi

elif [ "$OS_TYPE" == "Linux" ] && command -v pacman &> /dev/null; then
    # Arch and derivatives (Omarchy, Manjaro, EndeavourOS): uv and deno are
    # in the official repos, so everything comes from pacman.
    if [ $SKIP_DENO -eq 0 ]; then PKGS_TO_INSTALL+=("deno"); fi
    echo "Checking for missing dependencies..."
    if [ ${#PKGS_TO_INSTALL[@]} -gt 0 ]; then
        echo "Installing dependencies via pacman: ${PKGS_TO_INSTALL[*]}"
        sudo pacman -S --needed --noconfirm "${PKGS_TO_INSTALL[@]}"
    else
        echo "All core dependencies (FFmpeg, uv, pactl) are already installed."
    fi

elif [ "$OS_TYPE" == "Linux" ]; then
    # Linux (Debian/Ubuntu/Raspberry Pi OS)
    if ! command -v apt-get &> /dev/null; then
        echo "Error: This script supports Debian-based (apt-get) and Arch-based (pacman) Linux distributions."
        exit 1
    fi

    echo "Checking for missing dependencies..."
    if [ ${#PKGS_TO_INSTALL[@]} -gt 0 ]; then
        echo "Updating package lists..."
        sudo apt-get update
        echo "Installing dependencies via apt: ${PKGS_TO_INSTALL[*]}"
        # Special handling for deno if it was in the list but needs curl install
        APT_PKGS=()
        for pkg in "${PKGS_TO_INSTALL[@]}"; do
            if [ "$pkg" != "deno" ] && [ "$pkg" != "uv" ]; then
                APT_PKGS+=("$pkg")
            fi
        done
        if [ ${#APT_PKGS[@]} -gt 0 ]; then
            sudo apt-get install -y "${APT_PKGS[@]}"
        fi
    else
        echo "All core dependencies (FFmpeg) are already installed."
    fi

    if [ $SKIP_UV -eq 0 ] && ! command -v uv &> /dev/null; then
        echo "Installing uv..."
        curl -fsSL https://astral.sh/uv/install.sh | sh
        # Add uv to PATH for the current session. Default install is ~/.local/bin or ~/.cargo/bin
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi

    if [ $SKIP_DENO -eq 0 ] && ! command -v deno &> /dev/null; then
        echo "Installing Deno..."
        curl -fsSL https://deno.land/install.sh | sh
        # Add Deno to PATH for the current session
        export DENO_INSTALL="$HOME/.deno"
        export PATH="$DENO_INSTALL/bin:$PATH"
    fi
else
    echo "Error: Unsupported OS ($OS_TYPE)"
    exit 1
fi

# Install pikaraoke
echo "Installing pikaraoke via uv..."

if [ "$LOCAL" == "y" ]; then SOURCE="."; else SOURCE="$PACKAGE_SOURCE"; fi
EXTRA_ARGS=()
if [ "$AI" == "y" ]; then
    echo "Including the AI add-on..."
    if [ "$LOCAL" == "y" ]; then SOURCE=".[ai]"; else SOURCE="${PACKAGE_SOURCE/pikaraoke @/pikaraoke[ai] @}"; fi
    # PyTorch is built separately for each kind of graphics card.
    TORCH_BACKEND="auto"
    if [ "$OS_TYPE" == "Linux" ]; then
        if command -v lspci &> /dev/null && lspci | grep -iE "vga|3d|display" | grep -qi nvidia; then
            TORCH_BACKEND="auto"
        elif [ -e /dev/kfd ] && command -v lspci &> /dev/null && lspci | grep -iE "vga|3d|display" | grep -qiE "amd|ati"; then
            TORCH_BACKEND="rocm7.2"
        else
            TORCH_BACKEND="cpu"
        fi
    fi
    # The vocal separator pins an old beartype that fails on new Pythons.
    OVERRIDES="$(mktemp)"
    echo "beartype>=0.22" > "$OVERRIDES"
    # Whisper asks for the NVIDIA build of triton, whose files would overwrite
    # the AMD build's (triton-rocm, which comes with PyTorch for ROCm).
    if [[ "$TORCH_BACKEND" == rocm* ]]; then
        echo 'triton; sys_platform == "never"' >> "$OVERRIDES"
    fi
    EXTRA_ARGS=(--torch-backend "$TORCH_BACKEND" --overrides "$OVERRIDES")
fi
if uv tool list | grep -q "pikaraoke"; then
    WAS_INSTALLED=1
    echo "PiKaraoke is already installed. Upgrading..."
    # Reinstall rather than "uv tool upgrade": the archive URL never changes, so
    # only a refetch picks up new commits, and it also replaces a PyPI install.
    uv tool install --force --reinstall "${EXTRA_ARGS[@]}" "$SOURCE"
else
    WAS_INSTALLED=0
    uv tool install "${EXTRA_ARGS[@]}" "$SOURCE"
fi

# 6. Create Desktop Shortcuts
if [ $INSTALL_SHORTCUTS -eq 1 ]; then
    echo "Creating Desktop Shortcuts..."
    PIKARAOKE_BIN=$(command -v pikaraoke || echo "$HOME/.local/bin/pikaraoke")
    SHARE_DIR="$HOME/.local/share/pikaraoke"
    mkdir -p "$SHARE_DIR"
    # Linux launchers render PNG; macOS app icons take .icns.
    if [ "$OS_TYPE" == "Darwin" ]; then ICON_FILE="logo.icns"; else ICON_FILE="logo.png"; fi
    ICON_PATH="$SHARE_DIR/$ICON_FILE"
    ICON_URL="https://raw.githubusercontent.com/configure-ng/pikaraoke/refs/heads/master/pikaraoke/static/icons/$ICON_FILE"
    if [ ! -f "$ICON_PATH" ]; then
        curl -fsSL "$ICON_URL" -o "$ICON_PATH" || echo "Warning: Could not download icon"
    fi

    if [ "$OS_TYPE" == "Darwin" ]; then
        # macOS Shortcut creation
        create_macos_app() {
            local app_name="$1"
            local args="$2"
            local app_path="$HOME/Desktop/$app_name.app"

            # Create a simple app wrapper using AppleScript that launches in Terminal
            # We use 'do script' to ensure it runs in a shell with user paths (ffmpeg, etc)
            osacompile -o "$app_path" -e "tell application \"Terminal\"
                activate
                do script \"$PIKARAOKE_BIN $args\"
            end tell"

            if [ -f "$ICON_PATH" ]; then
                # Set the icon for the app
                osascript <<EOF
use framework "Foundation"
use framework "AppKit"

set filePath to POSIX path of "$app_path"
set imagePath to POSIX path of "$ICON_PATH"

set theImage to (current application's NSImage's alloc()'s initWithContentsOfFile:imagePath)
(current application's NSWorkspace's sharedWorkspace()'s setIcon:theImage forFile:filePath options:0)
EOF
            fi
        }

        create_macos_app "PiKaraoke" ""
        create_macos_app "PiKaraoke (headless)" "--headless"
        echo "macOS shortcuts created on Desktop."

    elif [ "$OS_TYPE" == "Linux" ]; then
        # Linux Shortcut creation
        create_linux_desktop() {
            local name="$1"
            local args="$2"
            local filename="$3"
            local target="$4/$filename"

            cat <<EOF > "$target"
[Desktop Entry]
Version=1.0
Type=Application
Name=$name
Exec=$PIKARAOKE_BIN $args
Icon=$ICON_PATH
Terminal=true
Categories=AudioVideo;Player;
EOF
            chmod +x "$target"
        }

        # The app launcher entry is what tiling desktops (e.g. Omarchy) show;
        # there may be no Desktop folder at all.
        APPS_DIR="$HOME/.local/share/applications"
        mkdir -p "$APPS_DIR"
        create_linux_desktop "PiKaraoke" "" "PiKaraoke.desktop" "$APPS_DIR"
        create_linux_desktop "PiKaraoke (headless)" "--headless" "PiKaraoke-headless.desktop" "$APPS_DIR"
        echo "PiKaraoke added to the application launcher."
        if [ -d "$HOME/Desktop" ]; then
            create_linux_desktop "PiKaraoke" "" "PiKaraoke.desktop" "$HOME/Desktop"
            create_linux_desktop "PiKaraoke (headless)" "--headless" "PiKaraoke-headless.desktop" "$HOME/Desktop"
            echo "Linux shortcuts created on Desktop."
        fi
    fi
fi

echo ""
echo "--------------------------------------------------------"
echo "Installation complete!"
echo "Please restart your terminal or run 'source ~/.bashrc' (or ~/.zshrc) for PATH changes to take effect."
echo "Then, simply run: pikaraoke"
if [ $INSTALL_SHORTCUTS -eq 1 ]; then
    echo "Or use the shortcuts created on the Desktop."
fi
echo "--------------------------------------------------------"

# Offer to set an admin password while the box is still open to everyone.
# Skipped for -y/--yes and for a non-interactive shell (curl | bash), both of
# which leave the open-by-default state untouched.
PIKARAOKE_BIN=$(command -v pikaraoke || echo "$HOME/.local/bin/pikaraoke")
DEFAULT_CONFIG="$HOME/.pikaraoke/config.ini"
OFFER_PASSWORD=1
if [ "$WAS_INSTALLED" -eq 1 ]; then
    if [ ! -f "$DEFAULT_CONFIG" ]; then
        # An existing install keeping its config elsewhere, or never run: a
        # default-path password would orphan a file the server never reads.
        OFFER_PASSWORD=0
    elif "$PIKARAOKE_BIN" set-admin-password --status >/dev/null 2>&1; then
        OFFER_PASSWORD=0
    fi
fi
if [ "$OFFER_PASSWORD" -eq 1 ] && [ "$CONFIRM" == "y" ] && [ -t 0 ]; then
    echo ""
    echo "Setting an admin password is recommended to secure PiKaraoke. Without one,"
    echo "anyone on your network can control playback, edit songs and shut the system down."
    read -r -p "Set an admin password? [Y/n]: " REPLY_PW
    case "$REPLY_PW" in
        [Nn]*) echo "Skipped. PiKaraoke stays open to everyone on the network." ;;
        *) "$PIKARAOKE_BIN" set-admin-password || true ;;
    esac
fi
