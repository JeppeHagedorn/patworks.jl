# Start the Pluto server and open the beer notebook.
#
#     julia --project=notebooks start_pluto.jl
#
# In a GitHub Codespace the access secret is switched off, because the forwarded
# port already sits behind your GitHub login. Keep that port private: anyone who
# can reach a Pluto server can run code on it. Everywhere else Pluto keeps its
# secret and opens your browser with it.
println("Loading Pluto. If the packages are not precompiled yet, this takes a few minutes with no output.")
import Pluto
import Sockets

port = 1234
in_codespace = get(ENV, "CODESPACES", "false") == "true"
already_running = try
    close(Sockets.connect(port))
    true
catch
    false
end

if already_running
    println("Port $port is already in use, so Pluto is probably running. Open the forwarded port $port.")
else
    Pluto.run(;
        port,
        launch_browser=!in_codespace,
        require_secret_for_access=!in_codespace,
        require_secret_for_open_links=!in_codespace,
        notebook=joinpath(@__DIR__, "notebooks", "beer.jl"),
    )
end
