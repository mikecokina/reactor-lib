"""
TODO: in progress - idea is to detect abusive content from palin text retrieved from input
   images prompt / workflow / metadata and block processing based on content and predefined rules!

TODO: consider in the future adding small abuse detection neural network hwat will be robust to any kind of images.

NSFW / abuse / underage detection helpers over plain text.

No image loading, no ComfyUI graph parsing - callers hand you a string
(typically extracted from prompt / workflow / metadata) and get back
either a clean verdict or a hit with a reason.

Public API
----------
check_text(text, ...)          -> (blocked, reason)              # simple
classify(text, ...)            -> TextVerdict                    # rich
normalize(text)                -> str                            # pre-norm
ages_in(text)                  -> list[int]                      # all ages
has_nsfw_keyword(text)         -> str | None
has_strong_underage(text)      -> str | None
has_soft_underage(text)        -> str | None
has_underage_age(text, ...)    -> int | None                     # offending age

Detection order (first hit wins) in `check_text` / `classify`:
  1. strong underage word            -> always block
  2. numeric age < threshold         -> always block
  3. NSFW keyword                    -> block (maybe upgraded in step 4)
  4. soft underage + NSFW context    -> block (both required)
"""


class MetadataTextRule(object):
    """Applies text-based abuse rules to standard ComfyUI/WebUI flow metadata."""
    pass



def is_abusive(*args, **kwargs) -> bool:
    """Implement properly"""
    return False
