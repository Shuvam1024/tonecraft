# Changelog

## 0.2.0 - 2026-12-30

### Added

- HEIC/HEIF input through the optional `tonecraft[heif]` extra. Output is written as JPEG.
- ICC profile and EXIF metadata are kept on JPEG, PNG and TIFF export. Wide-gamut inputs
  such as Display P3 are converted to sRGB.
- 16-bit RGB TIFF input is preserved as 16-bit on output.

### Fixed

- Auto calibration keeps the colour of sunsets and firelight, and no longer lifts them
  toward middle grey.
- High-key scenes such as snow, fog and bright weddings are darkened by at most 0.5 EV.
- Dark backlit portraits are brightened by at most 0.5 EV, and a cooling white balance is
  left as shot.
- Deep blue underwater photos are corrected toward teal without turning the water grey.
  The report no longer calls that blue cast warm.
- `match-shoot` keeps golden light on a frame whose highlights are much warmer than the
  rest of the shoot.
- Reference matches that would strongly recolour a photo are eased.

### Known limits

- A green aurora can be treated as a green cast, which turns snow magenta.
- Some look reasons mention people, skin, sky or foliage that are not in the photo.
- RAW files are not read.
