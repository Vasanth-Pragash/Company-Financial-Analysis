# Contributing

1. Open an issue describing the problem or proposed improvement.
2. Fork the repository and create a branch for your change.
3. Keep changes focused. Reuse existing modules, remove unused code, and give each function a clear responsibility. Avoid general-purpose abstractions until there is a real need for them.
4. Preserve notebook/API compatibility, financial validation and stored data. Do not introduce company-specific query paths. Test behavior rather than internal implementation details.
5. Run `python -m compileall -q rag_v3 rag_web test` and `python -m unittest discover -s test -t . -v` from the project folder.
6. Open a pull request describing what changed, how it was tested and any remaining limitations.

Keep ingestion and query changes separate where possible: ingestion code revisions can invalidate saved processing checkpoints.

Use fictional data for examples and bug reports. Clear notebook outputs before committing. Never include private documents, database files, chats or credentials.

Contributions are made under the [repository license](LICENSE). The maintainer reviews pull requests and decides whether to merge them.
