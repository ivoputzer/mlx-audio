import neostandard from 'neostandard'

export default [
  ...neostandard({
    ignores: [
      'node_modules/**',
      'coverage/**',
      '**/*.d.ts'
    ]
  }),
  {
    languageOptions: {
      ecmaVersion: 'latest'
    }
  }
]
