#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./Transcribe.command --conversation
