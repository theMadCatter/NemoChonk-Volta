# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

# nemochonk-volta: parity/benchmark tool and the OpenAI-compatible server
add_subdirectory(fnfl-nemochonk-parity)
add_subdirectory(fnfl-nemochonk-server)
add_subdirectory(fnfl-nemochonk-multislot)
