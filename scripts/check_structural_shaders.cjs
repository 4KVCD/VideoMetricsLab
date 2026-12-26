// Exercise the exact CI command against isolated copies. A failed compiler
// or dependency lookup must not count as detecting a stale module.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {spawnSync} = require('node:child_process');

const source = path.join(__dirname, '../cpp/core/src');
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'vml-shader-'));
const check = () => spawnSync(process.execPath, [path.join(__dirname, 'embed_structural.cjs'), '--check', dir],
                              {encoding: 'utf8'});
try {
    const modules = ['structural_spv.inc', 'structural_wave.inc'];
    for (const name of ['structural.comp', ...modules])
        fs.copyFileSync(path.join(source, name), path.join(dir, name));
    const fresh = check();
    assert.equal(fresh.status, 0, fresh.stderr);
    for (const name of modules) {
        const file = path.join(dir, name);
        const original = fs.readFileSync(file);
        fs.writeFileSync(file, 'stale');
        const stale = check();
        assert.equal(stale.status, 1, stale.stderr);
        assert.ok(stale.stderr.includes('Stale embedded shader: ' + file), stale.stderr);
        assert.equal(fs.readFileSync(file, 'utf8'), 'stale');
        fs.writeFileSync(file, original);
    }
} finally {
    fs.rmSync(dir, {recursive: true});
}
