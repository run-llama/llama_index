# LlamaIndex Tools Integration: EveryInfra

Structured JSON data from **150+ public social, e-commerce, video, map, and company platforms (1,600+ Data & SEO/GEO APIs)** plus **17 live AI search tools** for LlamaIndex agents — pay-as-you-go in USD from `$0.56 / 1K` calls (per-key USD spend caps and RPM limits; failed synchronous calls are not charged).

- Documentation: [everyinfra.com/en/docs](https://everyinfra.com/en/docs?ref=d1-li-up-b1)
- Pricing (USD): [everyinfra.com/en/pricing](https://everyinfra.com/en/pricing?ref=d1-li-up-b1)
- Console & API Keys: [everyinfra.com/app](https://everyinfra.com/app?ref=d1-li-up-b1&ui_locales=en)
- No-Signup Instant Key ($10 USD+): [everyinfra.com/en/prepaid](https://everyinfra.com/en/prepaid?ref=d1-payfirst-li-b1)
- Autonomous Agent Key Guide: [everyinfra.com/auth.md](https://everyinfra.com/auth.md)
- Free Compact Catalog (150+ platforms, 1,600+ APIs; 1688 slug is `alibaba1688`): [api.everyinfra.com/api/v1/social/catalog?compact=1](https://api.everyinfra.com/api/v1/social/catalog?compact=1)
- Direct REST Endpoints: `POST https://api.everyinfra.com/api/v1/social` and `POST https://api.everyinfra.com/api/v1/search` (17 tools)

## Installation

```bash
pip install llama-index-tools-everyinfra
```

## Usage

```python
import os
from llama_index.tools.everyinfra import EveryInfraToolSpec

tool_spec = EveryInfraToolSpec(api_key=os.environ["EVERYINFRA_API_KEY"])
tools = tool_spec.to_tool_list()

# Extract platform-native YouTube captions ($0.56/1K)
print(tool_spec.extract_video_transcript("youtube", "https://www.youtube.com/watch?v=k8MffCphXJY"))

# Search Pinduoduo store listings or Xiaohongshu notes
print(tool_spec.pinduoduo_workflow("search", {"keyword": "wireless earbuds"}))
print(tool_spec.xiaohongshu_workflow("search", {"keyword": "wireless earbuds"}))
```
