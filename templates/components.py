def get_main_header(title: str, subtitle: str) -> str:
    return f"""
    <div class="main-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """


def get_sidebar_branding() -> str:
    return """
    <div class="sidebar-title">BFSI Assistant</div>
    <div class="sidebar-subtitle">Banking & Financial Services AI</div>
    """


def get_status_badge(label: str, is_ok: bool) -> str:

    status = "Ready" if is_ok else "Not Ready"

    return f"""
    <div style="
        font-size:12px;
        margin:4px 0;
        color:#b9d6ff;">
        {label}: {status}
    </div>
    """


def get_source_tag(source: str, mode: str) -> str:
    return (
        f'<div class="source-tag">'
        f'Source: {source} &nbsp;&middot;&nbsp; Mode: {mode}'
        f'</div>'
    )


def get_footer() -> str:
    return ""