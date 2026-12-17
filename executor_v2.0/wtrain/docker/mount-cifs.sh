#!/bin/bash

# Read environment variables with safe defaults
CONTROL_HOST=${CONTROL_HOST:-localhost}
CIFS_USER=${CIFS_USER:-wisrovi}
CIFS_PASS=${CIFS_PASS:-wyoloservice}
CIFS_PORT=${CIFS_PORT:-23449}
MINIO_PORT=${MINIO_PORT:-23439}

# Print Samba target without leaking plaintext credentials in container logs
echo
echo "╭────────────── Samba Configuration ─────────────╮"
echo "│ control_server_HOST : $(printf '%-26s' "$CONTROL_HOST") │"
echo "│ USER                : $(printf '%-26s' "$CIFS_USER") │"
echo "│ PASS                : $(printf '%-26s' "********") │"
echo "╰────────────────────────────────────────────────╯"

if ! command -v mount.cifs &> /dev/null; then
    echo "Installing cifs-utils..."
    apt-get update && apt-get install -y cifs-utils
fi

echo
echo "Mounting /wyolo/control_server ..."

FOLDER_MOUNT_DATASETS=/wyolo/control_server/datasets
FOLDER_MOUNT_CONFIG=/wyolo/control_server/config_versions
FOLDER_MOUNT_DB=/wyolo/control_server/api_database

mkdir -p "$FOLDER_MOUNT_DATASETS" "$FOLDER_MOUNT_CONFIG" "$FOLDER_MOUNT_DB"

umount "$FOLDER_MOUNT_DATASETS" 2>/dev/null || true
umount "$FOLDER_MOUNT_CONFIG" 2>/dev/null || true
umount "$FOLDER_MOUNT_DB" 2>/dev/null || true

chmod 777 -R "$FOLDER_MOUNT_DATASETS" "$FOLDER_MOUNT_CONFIG" "$FOLDER_MOUNT_DB" 2>/dev/null || true

mount_share() {
    local share_name="$1"
    local target_dir="$2"
    local base_opts="username=${CIFS_USER},password=${CIFS_PASS},port=${CIFS_PORT},file_mode=0777,dir_mode=0777,iocharset=utf8,noserverino,soft,timeo=150,retrans=3"

    echo "Mounting ${share_name} at ${target_dir}..."
    if mount -t cifs "//${CONTROL_HOST}/${share_name}" "${target_dir}" -o "${base_opts},vers=3.0" 2>/dev/null; then
        return 0
    fi
    if mount -t cifs "//${CONTROL_HOST}/${share_name}" "${target_dir}" -o "${base_opts},vers=2.1" 2>/dev/null; then
        return 0
    fi
    if mount -t cifs "//${CONTROL_HOST}/${share_name}" "${target_dir}" -o "username=${CIFS_USER},password=${CIFS_PASS},port=${CIFS_PORT},file_mode=0777,dir_mode=0777,iocharset=utf8"; then
        return 0
    fi
    echo "Error mounting ${share_name} from //${CONTROL_HOST}/${share_name}"
    return 1
}

mount_share "datasets" "$FOLDER_MOUNT_DATASETS"
DATASETS_MOUNT_RC=$?
ln -sf "$FOLDER_MOUNT_DATASETS" /datasets 2>/dev/null || true

mount_share "config_versions" "$FOLDER_MOUNT_CONFIG" || true
mount_share "api_database" "$FOLDER_MOUNT_DB" || true

mkdir -p /app/.dvc
cat << EOF > /app/.dvc/config
[core]
    autostage = true
    remote = minio

[remote "minio"]
    url = s3://dvcstorage
    endpointurl = http://${CONTROL_HOST}:${MINIO_PORT}
    access_key_id = ${CIFS_USER}
    secret_access_key = ${CIFS_PASS}
    jobs = 8
    read_timeout = 300
EOF

echo "Validating CIFS mount status and write permissions..."
if grep -qs " ${FOLDER_MOUNT_DATASETS} " /proc/mounts; then
    if touch "${FOLDER_MOUNT_DATASETS}/.mount_test_$$" 2>/dev/null; then
        rm -f "${FOLDER_MOUNT_DATASETS}/.mount_test_$$"
        echo "✓ Verification succeeded: CIFS shares mounted with write permissions."
    else
        echo "⚠️ WARNING: CIFS share is mounted read-only or write probe failed."
    fi
elif [ "$CONTROL_HOST" != "localhost" ] && [ "$DATASETS_MOUNT_RC" -ne 0 ]; then
    echo "❌ ERROR: CIFS datasets share failed to mount at ${FOLDER_MOUNT_DATASETS}."
    exit 1
fi
