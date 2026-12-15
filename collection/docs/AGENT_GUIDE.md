# Operator CLI

`scripts/mmagent.py` is a standard-library client for the collection service. Each operator controls a simulation session over WebSocket (`ws://`). Give each client a private working directory for control state and camera images. For remote access, tunnel to the server’s loopback listener.

```bash
umask 077
mkdir -p runs/client
python -m scripts.mmagent start --server http://127.0.0.1:5700 \
  --token-file runs/collection/private/access-token --dir runs/client \
  --name operator-demo --model local-client
python -m scripts.mmagent --dir runs/client status
python -m scripts.mmagent --dir runs/client look --views base,side
```

`start` claims the next scene. Use `--session` to attach to a specific session and `--model` to record the controller label in the session history. Keep the daemon running while controlling the scene.

`go` executes the recommended assist. Use `grasp`, `place`, `nav`, `tuck` or `move` to select an action. To revisit an earlier state, `pause`, `rewind`, then `handback` to resume the background driver. Use `finish` to check completion once all objects are home. `stop` disconnects the client. Run `python -m scripts.mmagent COMMAND --help` for command arguments.
