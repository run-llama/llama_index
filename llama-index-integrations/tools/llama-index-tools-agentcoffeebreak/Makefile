# HELP
.PHONY: help
help: ## Show all Makefile targets
	@grep -E "^[a-zA-Z_-]+:.*?## .*" $(MAKEFILE_LIST) | sort

.PHONY: test
test: ## Run tests
	pytest tests/
