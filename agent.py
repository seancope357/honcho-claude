#!/usr/bin/env python3
"""Claude agent with Honcho persistent memory.

A CLI chat agent that uses Honcho for stateful, evolving memory
and Claude for intelligent responses. Honcho's background reasoning
builds representations of you over time, making Claude increasingly
personalized across conversations.

Usage:
    python agent.py                    # New session
    python agent.py --session my-chat  # Resume or name a session
    python agent.py --insight "What does Sean like?"  # Query memory directly
"""

import argparse
import os
import sys
from datetime import datetime

import anthropic
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from honcho import Honcho
from honcho.api_types import PeerConfig, SessionPeerConfig

load_dotenv()

# --- Configuration ---

WORKSPACE_ID = os.getenv("HONCHO_WORKSPACE_ID", "honcho-claude")
HONCHO_URL = os.getenv("HONCHO_BASE_URL", "http://localhost:8000")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
USER_PEER_ID = os.getenv("USER_PEER_ID", "cope")
ASSISTANT_PEER_ID = os.getenv("ASSISTANT_PEER_ID", "claude")

SYSTEM_PROMPT = """You are Claude, a helpful AI assistant with persistent, evolving memory powered by Honcho.

You're chatting with {user_id}. You have a memory system that learns about people over time through background reasoning. As conversations happen, the system extracts premises, draws conclusions, recognizes patterns, and builds an evolving representation of each person you interact with.

{memory_context}

Guidelines:
- Be natural, direct, and helpful
- Reference what you know about the user when relevant, but don't be creepy about it
- If you notice the memory context contains useful information, weave it naturally into your responses
- Your memory improves over time - early conversations will have less context, and that's fine
- Be honest when you don't know or remember something"""

console = Console()


def create_honcho_client() -> Honcho:
    """Initialize the Honcho client pointing at the local server."""
    return Honcho(
        workspace_id=WORKSPACE_ID,
        base_url=HONCHO_URL,
    )


def setup_peers(honcho: Honcho) -> tuple:
    """Create or retrieve the user and assistant peers with observation config."""
    # User peer: observe_me=True so Honcho reasons about them
    user = honcho.peer(
        USER_PEER_ID,
        configuration=PeerConfig(observe_me=True),
    )

    # Assistant peer: observe_me=False (don't waste compute on deterministic agent)
    assistant = honcho.peer(
        ASSISTANT_PEER_ID,
        configuration=PeerConfig(observe_me=False),
    )

    return user, assistant


def setup_session(honcho: Honcho, session_id: str, user, assistant) -> object:
    """Create or retrieve a session and configure peer observation."""
    session = honcho.session(session_id)

    # Add both peers to the session
    # Claude observes the user (observe_others=True) to build its own perspective
    # User allows being observed (observe_me=True)
    session.add_peers([
        (user, SessionPeerConfig(observe_me=True)),
        (assistant, SessionPeerConfig(observe_others=True, observe_me=False)),
    ])

    return session


def get_memory_context(user, assistant, session) -> str:
    """Build memory context string from Honcho's representations."""
    parts = []

    # Try to get the user's peer card (biographical facts)
    try:
        card = user.get_card()
        if card:
            parts.append("Key facts about the user:\n" + "\n".join(f"- {item}" for item in card))
    except Exception:
        pass

    # Try to get Claude's representation of the user (multi-perspective)
    try:
        rep = assistant.representation(
            target=user,
            session=session,
            search_top_k=20,
            include_most_frequent=True,
            max_conclusions=30,
        )
        if rep and rep.strip():
            parts.append(f"Your evolving understanding of {USER_PEER_ID}:\n{rep}")
    except Exception:
        pass

    if not parts:
        return "You don't have much memory context yet. This will build up over time as you chat."

    return "\n\n".join(parts)


def build_messages(session, user, assistant, user_input: str) -> tuple:
    """Get conversation context from Honcho and build the Claude message list."""
    # Get session context with the user's representation from Claude's perspective
    try:
        ctx = session.context(
            summary=True,
            peer_target=USER_PEER_ID,
            peer_perspective=ASSISTANT_PEER_ID,
        )
        messages = ctx.to_anthropic(assistant=assistant)
    except Exception:
        messages = []

    # Add current user message
    messages.append({"role": "user", "content": user_input})

    # Ensure messages alternate properly for Anthropic API
    messages = ensure_alternating_roles(messages)

    # Build memory context for system prompt
    memory_context = get_memory_context(user, assistant, session)

    system = SYSTEM_PROMPT.format(
        user_id=USER_PEER_ID,
        memory_context=memory_context,
    )

    return system, messages


def ensure_alternating_roles(messages: list[dict]) -> list[dict]:
    """Ensure messages alternate between user and assistant roles for the Anthropic API."""
    if not messages:
        return messages

    cleaned = []
    for msg in messages:
        if cleaned and cleaned[-1]["role"] == msg["role"]:
            # Merge consecutive same-role messages
            cleaned[-1]["content"] += "\n\n" + msg["content"]
        else:
            cleaned.append(dict(msg))

    # Anthropic requires the first message to be from the user
    if cleaned and cleaned[0]["role"] == "assistant":
        cleaned.insert(0, {"role": "user", "content": "[conversation history]"})

    return cleaned


def chat(honcho, session, user, assistant, user_input: str) -> str:
    """Send a message and get Claude's response, storing both in Honcho."""
    claude_client = anthropic.Anthropic()

    system, messages = build_messages(session, user, assistant, user_input)

    # Stream Claude's response
    response_parts = []
    console.print()
    with console.status("[bold blue]Thinking...", spinner="dots"):
        response = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=system,
            messages=messages,
        )

    assistant_response = response.content[0].text
    response_parts.append(assistant_response)

    full_response = "".join(response_parts)

    # Store both messages in Honcho for background reasoning
    session.add_messages([
        user.message(user_input),
        assistant.message(full_response),
    ])

    return full_response


def query_insight(honcho, user, query: str) -> str:
    """Query Honcho's dialectic endpoint about the user directly."""
    result = user.chat(query, reasoning_level="medium")
    return result or "No insights available yet. Chat more to build up memory."


def print_welcome(session_id: str):
    """Print the welcome banner."""
    console.print()
    console.print(Panel(
        Text.from_markup(
            "[bold]Claude + Honcho Memory Agent[/bold]\n"
            f"Session: [cyan]{session_id}[/cyan]\n"
            f"Workspace: [dim]{WORKSPACE_ID}[/dim]\n\n"
            "[dim]Commands:[/dim]\n"
            "  [bold]/new[/bold]         Start a new session\n"
            "  [bold]/insight[/bold] Q   Query memory about the user\n"
            "  [bold]/status[/bold]      Check reasoning queue status\n"
            "  [bold]/card[/bold]        Show user's peer card\n"
            "  [bold]/sessions[/bold]    List recent sessions\n"
            "  [bold]/quit[/bold]        Exit"
        ),
        border_style="blue",
    ))
    console.print()


def handle_command(cmd: str, honcho, session, user, assistant) -> tuple:
    """Handle slash commands. Returns (should_continue, new_session_or_None)."""
    parts = cmd.strip().split(maxsplit=1)
    command = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    if command == "/quit":
        console.print("[dim]Goodbye.[/dim]")
        return False, session

    elif command == "/new":
        new_id = args or f"cli-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        new_session = setup_session(honcho, new_id, user, assistant)
        console.print(f"[green]New session:[/green] {new_id}")
        return True, new_session

    elif command == "/insight":
        if not args:
            console.print("[yellow]Usage: /insight <question about the user>[/yellow]")
            return True, session
        with console.status("[bold blue]Querying memory...", spinner="dots"):
            result = query_insight(honcho, user, args)
        console.print(Panel(Markdown(result), title="Memory Insight", border_style="green"))
        return True, session

    elif command == "/status":
        try:
            status = honcho.queue_status()
            console.print(Panel(
                f"Pending: {status.pending}\nProcessing: {status.processing}",
                title="Queue Status",
                border_style="cyan",
            ))
        except Exception as e:
            console.print(f"[red]Error checking status: {e}[/red]")
        return True, session

    elif command == "/card":
        try:
            card = user.get_card()
            if card:
                console.print(Panel(
                    "\n".join(f"- {item}" for item in card),
                    title=f"Peer Card: {USER_PEER_ID}",
                    border_style="magenta",
                ))
            else:
                console.print("[dim]No peer card yet. Chat more to build one.[/dim]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
        return True, session

    elif command == "/sessions":
        try:
            page = user.sessions()
            for s in page.items:
                active = "[green]active[/green]" if s.is_active else "[dim]inactive[/dim]"
                console.print(f"  {s.id} ({active})")
            if not page.items:
                console.print("[dim]No sessions yet.[/dim]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
        return True, session

    else:
        console.print(f"[yellow]Unknown command: {command}[/yellow]")
        return True, session


def main():
    parser = argparse.ArgumentParser(description="Claude + Honcho Memory Agent")
    parser.add_argument("--session", "-s", help="Session ID to use or resume")
    parser.add_argument("--insight", "-i", help="Query memory and exit")
    args = parser.parse_args()

    # Validate API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        console.print("[red]Error: ANTHROPIC_API_KEY not set.[/red]")
        console.print("Set it in .env or your environment.")
        sys.exit(1)

    # Initialize
    try:
        honcho = create_honcho_client()
        user, assistant = setup_peers(honcho)
    except Exception as e:
        console.print(f"[red]Failed to connect to Honcho at {HONCHO_URL}[/red]")
        console.print(f"[red]{e}[/red]")
        console.print("\nMake sure the Honcho server is running:")
        console.print("  cd server && docker compose up -d")
        sys.exit(1)

    # Insight mode: query and exit
    if args.insight:
        with console.status("[bold blue]Querying memory...", spinner="dots"):
            result = query_insight(honcho, user, args.insight)
        console.print(Panel(Markdown(result), title="Memory Insight", border_style="green"))
        return

    # Chat mode
    session_id = args.session or f"cli-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    session = setup_session(honcho, session_id, user, assistant)

    print_welcome(session_id)

    while True:
        try:
            user_input = console.input("[bold]you:[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            should_continue, session = handle_command(
                user_input, honcho, session, user, assistant
            )
            if not should_continue:
                break
            continue

        try:
            response = chat(honcho, session, user, assistant, user_input)
            console.print()
            console.print(Panel(Markdown(response), title="claude", border_style="blue"))
        except anthropic.APIError as e:
            console.print(f"[red]Claude API error: {e}[/red]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    main()
