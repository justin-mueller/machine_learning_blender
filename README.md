# Kann ein neuronales Netz ein Pendel balancieren?

Zwei Kräfte, ein Pendel und eine einzige Vorgabe. Je länger das Pendel möglichst senkrecht nach oben zeigt, desto mehr Punkte gibt es. Wann das Netz Schwung holt, bremst oder gegensteuert, findet es selbst heraus.

**Schlägst du die 949,50 Punkte?** Öffne [pendulum-949.blend](examples/pendulum-949.blend) in Blender und drücke die Leertaste. Die Animation des bisherigen Rekords lässt sich ohne Training abspielen. Die [Ergebnisse aller 100 Generationen](examples/training.json) zeigen den Sprung von 786,53 auf 949,50 Punkte in Generation 70.

## Selbst ausprobieren

1. Lade das Repository über **Code → Download ZIP** herunter und entpacke es vollständig. Getestet mit **Blender 4.5.4 LTS**. Python und alle benötigten Pakete sind schon dabei.
2. Öffne `start.blend` in Blender. Wechsle in den **Text Editor**, wähle den Text **Main** und drücke dort **Alt + P**. Während des Trainings ist die Blender-Oberfläche beschäftigt.
3. Drücke nach dem Training die **Leertaste**. Die Animation liegt auch in `output/replay.blend`. Ein neuer Lauf ersetzt die Ergebnisse in `output/`. Das Beispiel in `examples/` bleibt erhalten.

### Unter Windows mit Live-Diagramm

Wenn Blender über den `PATH` oder die Umgebungsvariable `BLENDER_EXE` erreichbar ist, genügt ein Doppelklick auf `launch.cmd`. Für einen kurzen Probelauf in PowerShell kannst du den Pfad direkt angeben.

```powershell
$env:BLENDER_EXE = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
.\launch.cmd train -Generations 5 -Population 30
.\launch.cmd view
```

## Wie lernt das Netz?

[NEAT](https://github.com/CodeReclaimers/neat-python) entwickelt sowohl die Verbindungen und Gewichte als auch die Zahl der Neuronen. Das Netz liest die Position des Pendels in X und Z sowie die Änderung beider Werte seit dem letzten Frame. Seine beiden Ausgaben steuern die Stärke der linken und rechten Kraft.

Pro Frame gibt es `4 × (1 − Winkel / 180°)` Punkte. Der Winkel misst die Abweichung von der Senkrechten nach oben. Oben gibt es 4 Punkte, waagerecht 2 und unten 0. Bei **350 Frames** sind rechnerisch **1.400 Punkte** möglich. Fürs Gegensteuern gibt es keinen eigenen Bonus.

Der Referenzlauf startet mit 100 Netzen und läuft über 100 Generationen mit Seed 7. Zum Experimentieren findest du die Mutationsraten in [config](config) und die Bewertung in [experiment.py](experiment.py). Wenn du den Rekord knackst, teile gern dein Ergebnis mit Einstellungen und Replay als Issue!

Das mitgelieferte [NEAT-Python](neat/) enthält lokale Anpassungen. Für dieses Paket gilt die [BSD-3-Clause-Lizenz](neat/LICENSE).
