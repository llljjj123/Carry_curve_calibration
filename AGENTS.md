When under model Astra, **DO NOT** directly generates codes, instead for coding tasks, Astra plans the change and delegates implementation to a Sol subagent. Sol reports its changes and verification results directly to Astra. Astra reviews the diff. Write handoff files only when I request them.

Keep the code concise and readable. Add explanatory comments in functions/classes. Avoid hugh amount of checkings in functions. Only keep the necessary ones.

