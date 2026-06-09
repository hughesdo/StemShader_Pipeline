mat2 rotate2d(float r)
{
    return mat2(cos(r), sin(r), -sin(r), cos(r));
}

// Low / mid (cowbell!) / high bands
float getBands(out float lo, out float mid, out float hi)
{
    float sl = 0.0, sm = 0.0, sh = 0.0;
    for(int i = 0; i < 8; i++)
        sl += texture(iChannel0, vec2(float(i) / 64.0, 0.25)).r;
    for(int i = 0; i < 8; i++)
        sm += texture(iChannel0, vec2(0.22 + float(i) / 64.0, 0.25)).r;
    for(int i = 0; i < 8; i++)
        sh += texture(iChannel0, vec2(0.5 + float(i) / 64.0, 0.25)).r;
    lo = sl / 8.0; mid = sm / 8.0; hi = sh / 8.0;
    return (lo + mid + hi) / 3.0;
}

vec3 hueShift(vec3 col, float a)
{
    const vec3 k = vec3(0.57735);
    float c = cos(a), s = sin(a);
    return col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    float lo, mid, hi;
    float raw = getBands(lo, mid, hi);
    float audio = pow(smoothstep(0.05, 0.9, raw), 0.7);
    float bass = smoothstep(0.05, 0.9, lo);
    float treble = smoothstep(0.05, 0.9, hi);

    // COWBELL: sharp mid-band hit, curved hard so it cracks on every clang
    float cowbell = smoothstep(0.15, 0.7, mid);
    cowbell = pow(cowbell, 2.0);
    // Fast ring so each hit shakes, not just brightens
    float clang = cowbell * sin(iTime * 40.0) * 0.5 + cowbell * 0.5;

    float breath = audio * (sin(iTime * 8.0) * 0.5 + 0.5);

    // Cowbell pops the zoom and shakes rotation; bass still breathes
    float scale = 1.0 - audio * 0.12 - cowbell * 0.1;

    fragColor = vec4(0.0);
    vec3 p, q;
    for(float i = 1.0, j = 0.0, z = 0.0; i > 0.0; i -= 0.02)
    {
        vec2 uv = (fragCoord.xy * 2.0 - iResolution.xy) / iResolution.y * scale;
        z = i - dot(p = vec3(uv, 0), p);
        z = p.z += sqrt(max(z, -z / 1e6));
        p /= 2.0 + p.z;
        p.xz *= rotate2d(iTime + breath * 0.3 + clang * 0.25);
        j = cos(j) * dot(cos(q += p), sin(q.yzx)) / 0.3;
        fragColor += pow(z * z, 0.2) * i * pow(cos(j) * 0.5 + 0.5, 8.0) * (sin(i * 3e1 + vec4(0, 1, 2, 3)) + 1.0) / 8.0;
    }
    fragColor *= fragColor;

    // Brightness: smooth breath plus a hard cowbell flash
    fragColor.rgb *= 1.0 + breath * 0.8 + cowbell * 1.2;

    float hue = iTime * 0.05 + bass * 3.0 - treble * 1.2 + cowbell * 0.8;
    fragColor.rgb = hueShift(fragColor.rgb, hue);

    float gray = dot(fragColor.rgb, vec3(0.299, 0.587, 0.114));
    fragColor.rgb = mix(vec3(gray), fragColor.rgb, 1.0 + treble * 0.8 + cowbell * 0.6);
}