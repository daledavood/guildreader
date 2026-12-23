guildreader

Reads four things from a Battle Nations "Unit Information" screenshot: player name, unit, unit count and unit rank.

It runs on the CPU, on Linux, Windows or macOS, with Python 3.10 or newer. Everything it needs is in this folder.

Install:

    pip install -r guildreader/requirements.txt

Use:

    from guildreader import read
    result = read(image_bytes)

read() takes the bytes of an image file, a file path or a picture array. The result has ign, unit, count and rank. Each one has a value and a status, and the status is either "ok" or "unknown". When it is "unknown" the value is None and "why" gives the reason. The reader never guesses, so treat "unknown" as "ask for a clearer screenshot".

A rank badge that says "Max" comes back as the unit's number of ranks.

A unit that is being promoted (a timer on its skill bar) comes back as the rank it is going to: the badge's number plus one. The rank then also has "promoting": True and "badge" with the number the badge shows. If the skill bar is cut off or unclear the rank is "unknown", since it could be either.

The first call loads the text reader and takes a few seconds. After that a normal screenshot takes about 3 seconds, and a very large or stitched picture up to about 10. In a bot, run it off the event loop:

    result = await asyncio.to_thread(read, image_bytes)

On a server without a display, "import cv2" can fail with "libGL.so.1". The fix is to run "pip uninstall opencv-python" and then "pip install opencv-python-headless".

Limits. A field that is cropped out, covered, too blurry or too small comes back unknown. A picture without the "Skill Points" label gives unknown for everything. Screenshots under about half the size of a 1080p one start losing fields, counts first. A player name with a space in it comes back unknown. Two screenshots stitched into one picture are read as one of them, so send them separately. Only English screenshots have been tested. It was built and tested on Windows and has not been run on Linux yet.

Tests. No test gave a wrong value. 9 real screenshots, two of them units being promoted: 36 of 36 values read. 500 generated screenshots, half of them units being promoted (full size, shrunk to 50-80%, cropped or compressed): of the 239 promoting units 238 came back as the badge plus one and 1 as unknown, and of the 261 others 260 came back as the badge and 1 as unknown. 300 generated full-size screenshots: 1198 of 1200 values read. 140 generated screenshots shrunk to 50-80%, cropped or compressed: 529 of 560. 200 battle screenshots, which have no unit dialog: all unknown. 252 damaged copies of the real screenshots (blurred, rotated, mirrored, squashed, half cut off, numbers scribbled over, heavy JPEG, photo of a screen): 381 values read, all of them right, the rest unknown. 5 pictures that are not the game: all unknown. 81 pictures made of two screenshots stitched together: the values always came from one of the two, never a mix. Promotion has only been seen on the newer badge style in real screenshots.

The fonts in data/fonts are open-licensed (see data/fonts/LICENSES.txt). The rank badge shapes in data/glyphs/lakes are drawn from TT Lakes Neue Black, a commercial font by TypeType; the font file itself is not included.
