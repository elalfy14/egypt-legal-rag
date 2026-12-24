# egypt-legal-rag

Arabic legal retrieval-augmented generation with article-level citations.

## What this is

A retrieval-augmented generation (RAG) pipeline for Egyptian legal text. Answers are grounded in retrieved passages and cite the specific article they came from, so a reader can check the source instead of trusting the model.

## Status

Work in progress. The repository is being built in the open; nothing here is a published result yet.

## Planned pieces

- Ingest and normalize Arabic legal documents into article-level chunks
- Embed and index those chunks for retrieval
- Retrieve candidate articles per question, then generate an answer with article-level citations
- Evaluate retrieval and citation accuracy on a held-out question set

## Stack

Python.

## License

To be added.
