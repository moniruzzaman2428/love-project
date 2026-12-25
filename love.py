"""A photo made of "I love you" in 60 languages, as a 15 second video.

    python love.py                 use the photo named in config.json
    python love.py my_photo.jpg    use any other photo
    python love.py --pick          choose the photo in a window
    python love.py --check         show where the eyes and smile were found
    python love.py --preview       quick small video
    python love.py --frame 9       save one moment of the video as a picture
"""
import argparse
from pathlib import Path

from PIL import Image

from lovecode import face
from lovecode.common import load_config, load_rgb, load_words, resolve


def pick_photo():
    try:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        window.attributes("-topmost", True)
        chosen = filedialog.askopenfilename(
            title="Choose a photo", filetypes=[("Photos", "*.jpg *.jpeg *.png *.webp")])
        window.destroy()
        return chosen or None
    except Exception:            # no window system: keep the default photo
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", nargs="?", help="JPG or PNG with one clear face")
    parser.add_argument("--pick", action="store_true", help="choose the photo in a window")
    parser.add_argument("--check", action="store_true", help="only show the detected points")
    parser.add_argument("--preview", action="store_true", help="small video")
    parser.add_argument("--frame", type=float, metavar="SECONDS", help="save one video frame")
    parser.add_argument("--config", help="settings file (default: config.json)")
    args = parser.parse_args()

    config = load_config(args.config)
    chosen = args.photo or (pick_photo() if args.pick else None)
    default = resolve(config["photo"])
    if args.pick and not chosen:
        print(f"No photo chosen, so using {default.name}.")
    photo = Path(chosen).resolve() if chosen else default
    rgb = load_rgb(photo)
    points = face.points_for(photo, rgb)
    if not points["found"]:
        print("No face found, so I guessed. A clear, front facing photo works best.\n"
              "You can fix the points with: python love.py --check")
    if args.check:
        image, data = face.check(photo, rgb, points)
        print(f"Look at {image.name}. To correct a point, edit {data.name}")
        return

    from lovecode.portrait import Portrait
    from lovecode.video import Video
    print("Writing the photo in 60 languages...", flush=True)
    words = load_words()
    art = Portrait(rgb, points, words)
    own = photo == default
    folder = photo.parent
    poster = folder / ("love_portrait.jpg" if own else f"{photo.stem}_portrait.jpg")
    video = Video(config, art, words, points["third_name"])
    if args.frame is not None:
        Image.fromarray(video.render(args.frame)).save(folder / "frame.png")
        print("Saved: frame.png")
        return
    Image.fromarray(art.colour).save(poster, quality=92, subsampling=0, dpi=(300, 300))
    print(f"Picture saved: {poster.name} ({art.count:,} \u201cI love you\u201ds)")
    name = "preview.mp4" if args.preview else (
        "love_trend.mp4" if own else f"{photo.stem}_love.mp4")
    video.save(folder / name, args.preview)
    print(f"Video saved: {folder / name}")


if __name__ == "__main__":
    main()
