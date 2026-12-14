"""Build a static Netlify-ready publish directory from templates/ and static/."""
import os
import re
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "netlify_dist")
STATIC_SRC = os.path.join(BASE_DIR, "static")
TEMPLATE_SRC = os.path.join(BASE_DIR, "templates", "index.html")


def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Copy static assets
    shutil.copytree(STATIC_SRC, os.path.join(OUT_DIR, "static"))

    # Write runtime API config (override AGROVISION_API_BASE env var in Netlify UI if not using /api/* proxy)
    api_base = os.environ.get("AGROVISION_API_BASE", "").strip().rstrip("/")
    with open(os.path.join(OUT_DIR, "config.js"), "w", encoding="utf-8") as f:
        f.write(f'window.AGROVISION_API_BASE = "{api_base}";\n')

    # Convert Flask Jinja template into pure static index.html
    with open(TEMPLATE_SRC, "r", encoding="utf-8") as f:
        html = f.read()

    html = re.sub(
        r"""\{\{\s*url_for\(\s*['"]static['"]\s*,\s*filename=['"]([^'"]+)['"]\s*\)\s*\}\}""",
        r"/static/\1",
        html,
    )
    html = html.replace(
        '<script src="/static/app.js',
        '<script src="/config.js"></script>\n    <script src="/static/app.js',
    )

    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    login_src = os.path.join(BASE_DIR, "templates", "login.html")
    if os.path.exists(login_src):
        with open(login_src, "r", encoding="utf-8") as f:
            lhtml = f.read()
        lhtml = re.sub(
            r"""\{\{\s*url_for\(\s*['"]static['"]\s*,\s*filename=['"]([^'"]+)['"]\s*\)\s*\}\}""",
            r"/static/\1",
            lhtml,
        )
        lhtml = lhtml.replace("<script>", '<script src="/config.js"></script>\n    <script>', 1)
        with open(os.path.join(OUT_DIR, "login.html"), "w", encoding="utf-8") as f:
            f.write(lhtml)

    print(f"Built Netlify static bundle at: {OUT_DIR}")


if __name__ == "__main__":
    main()
