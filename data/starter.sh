nohup bash -c '
while pgrep -x awk >/dev/null; do
    echo "$(date): Waiting for scan to finish..."
    sleep 30
done

echo "$(date): Scan process ended."
sleep 60

echo "$(date): Starting preparation pipeline."
bash ./prepare_cluster.sh
' > pipeline_launcher.log 2>&1 &
