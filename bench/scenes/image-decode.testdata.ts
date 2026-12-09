/** A 16 x 16 baseline JPEG (PIL, quality 95, 4:4:4): four flat quadrants, colours below (row-major: top-left, top-right, bottom-left, bottom-right). */
export const JPEG_QUADRANTS_B64 =
  '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAQABADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5br+fz/Xw+sK/Mz/ljPgOv+jw/tA/dCv+Xc/fD//Z';
export const JPEG_QUADRANT_COLOURS = [[220, 30, 30], [30, 200, 40], [40, 50, 230], [200, 200, 60]] as const;

/** An 8 x 6 WebP written by PIL (lossless, `exact`): pixel (x, y) = (30x, 40y, 7xy mod 256, 255, or 128 where (x + y) mod 3 = 0). */
export const WEBP_LOSSLESS_B64 = 'UklGRkYAAABXRUJQVlA4TDoAAAAvB0ABELkyRPQ/dhHR/4CCtm0Ywyl/it2hMB5zQDBJ0+fDx4fatA2YKT2HgKakKowRXxWaTxTwE15B';
/** The same picture as lossy WebP (quality 90; `VP8X` + `ALPH` + `VP8 `): colours within the codec's error, alpha exact (the ALPH chunk is lossless). */
export const WEBP_LOSSY_ALPHA_B64 = 'UklGRpwAAABXRUJQVlA4WAoAAAAQAAAABwAABQAAQUxQSBMAAAABD/DA/4iIIBBIZJJZb/qI/kfOAFZQOCBiAAAAEAIAnQEqCAAGAADAEiWwAnS3AAGQl3CDoAD+/09zPt9mrvwVP6B72fcQGjSxCD6vyLh/8q/Kg/1KFTAV57Zvr3/sTgkT/4a/8Gv+vGaOr/Won/xMf6OST/zT/+8XHHQAAAA=';
export const WEBP_SIZE = { width: 8, height: 6 } as const;
export const webpExpectedPixel = (x: number, y: number): [number, number, number, number] => [x * 30, y * 40, (x * y * 7) % 256, (x + y) % 3 ? 255 : 128];
