# The film

`docs/media/openrealityview_film.mp4`: 90 seconds, 1920 × 1080, 25 pictures per second, with music.

**What is real in it.** Every driving scene is an exact replay of a recorded drive of the planner (`runs/p6/v4/collect/gate1`), filmed again in MetaDrive with a better camera. The script refuses a take
when the replay differs from the record. The predicted risks come from world model v4. The two paths in "One moment, two futures" are the paths really driven. The paths in "It imagines before it moves" are a
sketch from simple car physics (`KINEMATIC_APPROX`), and only their colour comes from the model. Colours are graded for looks. The music is synthesised by `music.py`.

| Scene | Source |
|---|---|
| Title, six cameras | map 6128, arrived |
| It imagines, it arrives | map 6126, arrived after 361 m |
| One moment, two futures | map 6122: own course, and braking from step 141 |
| Interface | the built page `frontend/dist/showcase.html` |

The scenes are chosen examples. Of the 46 drives in that folder, 40 ended in an incident, 3 arrived and 3 ran out of time.

**Make it again** (needs the local run data; CPU and Intel graphics; the last rendering step alone took 8 minutes):

```bash
bash film/make.sh
```
