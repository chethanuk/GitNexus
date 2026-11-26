/**
 * Unit tests for checkAnalyzeRoot, the GITNEXUS_ANALYZE_ROOT confinement on
 * POST /api/analyze, against real temp directories. The route wiring and the
 * escape cases are covered over HTTP in
 * test/integration/server-analyze-root.test.ts; these cover the configuration
 * edges that would otherwise each need their own server.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { checkAnalyzeRoot } from '../../src/server/api.js';

describe('checkAnalyzeRoot', () => {
  let tmpDir = '';
  let root = '';

  beforeAll(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gitnexus-analyze-root-unit-'));
    root = path.join(tmpDir, 'allowed');
    fs.mkdirSync(path.join(root, 'repo'), { recursive: true });
  });

  afterAll(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it.each([
    { name: 'no root is configured', setting: () => undefined },
    { name: 'the root is blank', setting: () => '   ' },
    { name: 'the target is the root itself', setting: () => root, target: () => root },
    { name: 'the root has a trailing separator', setting: () => root + path.sep },
    { name: 'the root is the filesystem root', setting: () => path.parse(root).root },
  ])('allows the target when $name', async ({ setting, target }) => {
    const localPath = target ? target() : path.join(root, 'repo');
    expect(await checkAnalyzeRoot(localPath, 'path', setting())).toBeNull();
  });

  it.each([
    {
      name: 'a relative root',
      setting: () => 'allowed',
      expected: { status: 500, error: 'GITNEXUS_ANALYZE_ROOT must be an absolute path' },
    },
    {
      name: 'a root that does not exist',
      setting: () => path.join(tmpDir, 'missing'),
      target: () => path.join(tmpDir, 'missing', 'repo'),
      expected: { status: 500, error: 'GITNEXUS_ANALYZE_ROOT does not exist' },
    },
  ])('refuses every target with $name', async ({ setting, target, expected }) => {
    const localPath = target ? target() : path.join(root, 'repo');
    expect(await checkAnalyzeRoot(localPath, 'path', setting())).toEqual(expected);
  });

  it('names the request field in the error', async () => {
    expect(await checkAnalyzeRoot(tmpDir, 'asyncApiSpecPath', root)).toEqual({
      status: 403,
      error: '"asyncApiSpecPath" is outside GITNEXUS_ANALYZE_ROOT',
    });
  });
});
