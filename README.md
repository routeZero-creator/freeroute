# FreeRoute

A lightweight, free-first AI router built with FastAPI. It tries local models (Ollama) and free-tier providers (OpenRouter) first, with automatic failover, health checks, and cooldown handling when rate limits hit.

## Quick Start

1. Download or clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
