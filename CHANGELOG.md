# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Python package `crunja` with its build configuration and development tooling.
- Registry of building blocks: `crunja.register` adds a block under a kind and a name;
  an unknown name gives an error that lists the available ones.
