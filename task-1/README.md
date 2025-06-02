
```
tira-cli code-submission \
        --mount-hf-model unsloth/mistral-7b-instruct-v0.3-bnb-4bit arka08652/orpo_trained_advertise sentence-transformers/all-mpnet-base-v2 \
	--path . \
	--task advertisement-in-retrieval-augmented-generation-2025 \
	--dataset ads-in-rag-task-1-generation-spot-check-20250423_1-training \
	--dry-run
```



```
tira-cli code-submission \
        --mount-hf-model unsloth/mistral-7b-instruct-v0.3-bnb-4bit arka08652/orpo_trained_advertise-v0.2 sentence-transformers/all-mpnet-base-v2 \
	--path . \
	--task advertisement-in-retrieval-augmented-generation-2025 \
	--dataset ads-in-rag-task-1-generation-spot-check-20250423_1-training \
	--dry-run
```
