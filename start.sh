#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVER_DIR="$PROJECT_DIR/server"

RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
DIM='\033[2m'
NC='\033[0m'

echo -e "${CYAN}=== Honcho + Claude Agent Setup ===${NC}"

# --- Clone Honcho server if needed ---
if [ ! -d "$SERVER_DIR" ]; then
    echo -e "\n${CYAN}Cloning Honcho server...${NC}"
    git clone https://github.com/plastic-labs/honcho.git "$SERVER_DIR"

    # Create default server config
    cp "$SERVER_DIR/docker-compose.yml.example" "$SERVER_DIR/docker-compose.yml"
    cp "$SERVER_DIR/config.toml.example" "$SERVER_DIR/config.toml"

    cat > "$SERVER_DIR/.env" <<'ENVEOF'
# Honcho Server Environment Variables
# Fill in your API keys below

# Anthropic - powers all reasoning (deriver, dialectic, summary, dream)
LLM_ANTHROPIC_API_KEY=

# OpenAI - powers embeddings only (Anthropic has no embedding API)
LLM_OPENAI_API_KEY=
ENVEOF

    echo -e "${GREEN}Server cloned. Configure API keys in server/.env before continuing.${NC}"
fi

# --- Check prerequisites ---
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is required but not installed.${NC}"
    exit 1
fi

if ! docker info &> /dev/null 2>&1; then
    echo -e "${RED}Error: Docker daemon is not running.${NC}"
    exit 1
fi

# --- Check API keys ---
check_env_key() {
    local file="$1" key="$2" label="$3"
    if grep -q "^${key}=$" "$file" 2>/dev/null || ! grep -q "^${key}=" "$file" 2>/dev/null; then
        echo -e "${RED}Missing: ${label}${NC}"
        echo -e "${DIM}  Set it in: ${file}${NC}"
        return 1
    fi
    return 0
}

echo -e "\n${CYAN}Checking API keys...${NC}"
KEYS_OK=true

if ! check_env_key "$SERVER_DIR/.env" "LLM_ANTHROPIC_API_KEY" "Anthropic API key (server reasoning)"; then
    KEYS_OK=false
fi
if ! check_env_key "$SERVER_DIR/.env" "LLM_OPENAI_API_KEY" "OpenAI API key (server embeddings)"; then
    KEYS_OK=false
fi
if ! check_env_key "$PROJECT_DIR/.env" "ANTHROPIC_API_KEY" "Anthropic API key (agent chat)"; then
    KEYS_OK=false
fi

if [ "$KEYS_OK" = false ]; then
    echo -e "\n${RED}Please set the missing API keys and re-run.${NC}"
    echo -e "${DIM}Tip: Your Anthropic key goes in two places:${NC}"
    echo -e "${DIM}  server/.env  -> LLM_ANTHROPIC_API_KEY=sk-ant-...${NC}"
    echo -e "${DIM}  .env         -> ANTHROPIC_API_KEY=sk-ant-...${NC}"
    exit 1
fi

echo -e "${GREEN}API keys OK${NC}"

# --- Start Honcho server ---
echo -e "\n${CYAN}Starting Honcho server...${NC}"
cd "$SERVER_DIR"

if docker compose ps --status running 2>/dev/null | grep -q "api"; then
    echo -e "${GREEN}Honcho server already running${NC}"
else
    docker compose up -d --build
    echo -e "${DIM}Waiting for server health check...${NC}"

    for i in $(seq 1 30); do
        if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
            echo -e "${GREEN}Honcho server is healthy${NC}"
            break
        fi
        if [ "$i" -eq 30 ]; then
            echo -e "${RED}Server failed to start. Check: docker compose logs${NC}"
            exit 1
        fi
        sleep 2
    done
fi

# --- Install Python dependencies ---
echo -e "\n${CYAN}Installing Python dependencies...${NC}"
cd "$PROJECT_DIR"

VENV_DIR="$PROJECT_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
    if command -v uv &> /dev/null; then
        uv venv "$VENV_DIR"
    else
        python3 -m venv "$VENV_DIR"
    fi
fi

source "$VENV_DIR/bin/activate"

if command -v uv &> /dev/null; then
    uv pip install -e "$SERVER_DIR/sdks/python" anthropic python-dotenv rich 2>&1 | grep -v "already satisfied" || true
else
    pip install -e "$SERVER_DIR/sdks/python" anthropic python-dotenv rich 2>&1 | grep -v "already satisfied" || true
fi

echo -e "${GREEN}Dependencies installed${NC}"

# --- Run agent ---
echo -e "\n${CYAN}Starting agent...${NC}\n"
cd "$PROJECT_DIR"
"$VENV_DIR/bin/python" agent.py "$@"
