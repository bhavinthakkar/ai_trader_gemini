#!/usr/bin/env bash
# ==============================================================================
# AI Trader - Raspberry Pi / Linux Systemd Services Installer
# ==============================================================================
set -e

WITH_MOBILE=false
for arg in "$@"; do
    case "$arg" in
        --with-mobile)
            WITH_MOBILE=true
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: sudo bash systemd/install_services.sh [--with-mobile]"
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Identify target user (the non-root user who owns the repository)
if [ -n "$SUDO_USER" ]; then
    TARGET_USER="$SUDO_USER"
else
    TARGET_USER="$USER"
fi

if [ "$EUID" -ne 0 ]; then
    echo "❌ Error: This script must be run with sudo privileges."
    echo "Usage: sudo bash systemd/install_services.sh"
    exit 1
fi

echo "============================================================"
echo " 🚀 Installing AI Trader Systemd Services on Raspberry Pi"
echo "============================================================"
echo " Target User:        ${TARGET_USER}"
echo " Project Directory:  ${PROJECT_DIR}"
echo " Virtualenv Python:  ${PROJECT_DIR}/venv/bin/python"
echo "============================================================"

# Verify venv exists
if [ ! -f "${PROJECT_DIR}/venv/bin/python" ]; then
    echo "❌ Virtual environment not found at ${PROJECT_DIR}/venv."
    echo "Please create it first: python3 -m venv venv && ./venv/bin/pip install -r requirements.txt"
    exit 1
fi

# Configure and install ai-trader-api.service
sed -e "s|{{USER}}|${TARGET_USER}|g" \
    -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
    "${SCRIPT_DIR}/ai-trader-api.service" > /etc/systemd/system/ai-trader-api.service

# Configure and install ai-trader-web.service
sed -e "s|{{USER}}|${TARGET_USER}|g" \
    -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
    "${SCRIPT_DIR}/ai-trader-web.service" > /etc/systemd/system/ai-trader-web.service

# Configure and install ai-trader-tailscale.service (Serve & Funnel Gateway)
cp "${SCRIPT_DIR}/ai-trader-tailscale.service" /etc/systemd/system/ai-trader-tailscale.service

TAILSCALE_INSTALLED=false
if which tailscale >/dev/null 2>&1; then
    echo "🌐 Configuring Tailscale operator permissions for ${TARGET_USER}..."
    tailscale set --operator="${TARGET_USER}" 2>/dev/null || true
    TAILSCALE_INSTALLED=true
fi

# Configure and install ai-trader-scanner.service & timer
sed -e "s|{{USER}}|${TARGET_USER}|g" \
    -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
    "${SCRIPT_DIR}/ai-trader-scanner.service" > /etc/systemd/system/ai-trader-scanner.service

cp "${SCRIPT_DIR}/ai-trader-scanner.timer" /etc/systemd/system/ai-trader-scanner.timer

# Ensure logs and data directories exist with correct permissions
mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/data"
chown -R "${TARGET_USER}:${TARGET_USER}" "${PROJECT_DIR}/logs" "${PROJECT_DIR}/data" 2>/dev/null || true

# Configure and install ai-trader-danelfin-daily.service & timer
sed -e "s|{{USER}}|${TARGET_USER}|g" \
    -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
    "${SCRIPT_DIR}/ai-trader-danelfin-daily.service" > /etc/systemd/system/ai-trader-danelfin-daily.service

cp "${SCRIPT_DIR}/ai-trader-danelfin-daily.timer" /etc/systemd/system/ai-trader-danelfin-daily.timer

# Configure and install ai-trader-danelfin-first-boot.service (runs once on first boot without timer)
sed -e "s|{{USER}}|${TARGET_USER}|g" \
    -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
    "${SCRIPT_DIR}/ai-trader-danelfin-first-boot.service" > /etc/systemd/system/ai-trader-danelfin-first-boot.service

# Detect npx for mobile service (Expo Metro Bundler)
TARGET_HOME=$(getent passwd "$TARGET_USER" | cut -d: -f6)
NPX_BIN=""
for candidate in "$(which npx 2>/dev/null)" "${TARGET_HOME}/.local/node/bin/npx" "/usr/local/bin/npx" "/usr/bin/npx"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
        NPX_BIN="$candidate"
        break
    fi
done

MOBILE_INSTALLED=false
if [ -n "$NPX_BIN" ] && [ -d "${PROJECT_DIR}/mobile_app" ]; then
    NODE_DIR="$(dirname "$NPX_BIN")"
    echo "📱 Configuring ai-trader-mobile.service using ${NPX_BIN}..."
    sed -e "s|{{USER}}|${TARGET_USER}|g" \
        -e "s|{{PROJECT_DIR}}|${PROJECT_DIR}|g" \
        -e "s|{{NPX_BIN}}|${NPX_BIN}|g" \
        -e "s|{{NODE_DIR}}|${NODE_DIR}|g" \
        "${SCRIPT_DIR}/ai-trader-mobile.service" > /etc/systemd/system/ai-trader-mobile.service
    MOBILE_INSTALLED=true
fi

# Reload systemd
echo "🔄 Reloading systemd daemon..."
systemctl daemon-reload

# Enable services to run on boot and start them now
echo "🟢 Enabling and starting ai-trader-api.service..."
systemctl enable --now ai-trader-api.service

echo "🟢 Enabling and starting ai-trader-web.service..."
systemctl enable --now ai-trader-web.service

if [ "$TAILSCALE_INSTALLED" = true ]; then
    echo "🟢 Enabling and starting ai-trader-tailscale.service (Tailscale Serve & Funnel on port 8501)..."
    systemctl enable --now ai-trader-tailscale.service
fi

echo "🟢 Enabling and starting ai-trader-scanner.timer (periodic scans)..."
systemctl enable --now ai-trader-scanner.timer

echo "🟢 Enabling and starting ai-trader-danelfin-daily.timer (daily Danelfin 25-stock pipeline)..."
systemctl enable --now ai-trader-danelfin-daily.timer

echo "🟢 Enabling ai-trader-danelfin-first-boot.service (triggers on first boot without timer)..."
systemctl enable ai-trader-danelfin-first-boot.service

if [ "$MOBILE_INSTALLED" = true ]; then
    if [ "$WITH_MOBILE" = true ]; then
        echo "🟢 Enabling and starting ai-trader-mobile.service (Expo Metro)..."
        systemctl enable --now ai-trader-mobile.service
    else
        echo "⏸️  ai-trader-mobile.service installed (disabled by default to save CPU/heat; pass --with-mobile or run 'sudo systemctl start ai-trader-mobile' when needed)."
        systemctl disable --now ai-trader-mobile.service 2>/dev/null || true
    fi
fi

echo ""
echo "============================================================"
echo " ✅ Installation Complete!"
echo "============================================================"
echo " Services configured to automatically start on boot:"
echo "   1. ai-trader-api.service              (FastAPI REST backend on port 8000)"
echo "   2. ai-trader-web.service              (Streamlit Web Dashboard on port 8501)"
if [ "$TAILSCALE_INSTALLED" = true ]; then
    echo "   •  ai-trader-tailscale.service        (Tailscale Serve & Funnel gateway on port 8501)"
fi
echo "   3. ai-trader-scanner.timer            (Periodic market scan runner)"
echo "   4. ai-trader-danelfin-daily.timer     (Daily Danelfin 25-stock AI analysis)"
if [ "$MOBILE_INSTALLED" = true ]; then
    echo "   5. ai-trader-mobile.service           (Expo Metro Mobile Bundler on port 8081)"
fi
echo ""
echo " Useful management commands:"
echo "   sudo systemctl status ai-trader-api"
echo "   sudo systemctl status ai-trader-web"
if [ "$TAILSCALE_INSTALLED" = true ]; then
    echo "   sudo systemctl status ai-trader-tailscale"
fi
if [ "$MOBILE_INSTALLED" = true ]; then
    echo "   sudo systemctl status ai-trader-mobile"
fi
echo "   journalctl -u ai-trader-api -f"
echo "   journalctl -u ai-trader-web -f"
if [ "$TAILSCALE_INSTALLED" = true ]; then
    echo "   journalctl -u ai-trader-tailscale -f"
fi
if [ "$MOBILE_INSTALLED" = true ]; then
    echo "   journalctl -u ai-trader-mobile -f"
fi
echo "============================================================"
