# Security policy

## Loading a model runs code
Loading a model generates Python code from the SBML file and **executes** it. A crafted model file can therefore run
arbitrary code with your user's permissions. **Only load models you trust.** There is no sandbox. This is how the
package works, not a vulnerability to report; a way to run code that does not go through the model file is one.

## Reporting a vulnerability
Please **do not** open a public issue. Use GitHub's private vulnerability reporting: the repository's **Security** tab,
then **Report a vulnerability**. Include what you found, how to reproduce it, and the affected version or commit.

If you find unpublished data, a secret or copyrighted material that should not be here, report it the same way.

## What to expect
One person maintains this project in spare time. Reports are handled on a best-effort basis, without promised response
times. You are credited in the advisory unless you prefer otherwise.

## Supported versions
Only the `main` branch receives fixes. There are no maintained older releases.

## Scope
The code in this repository. Report problems in PhosKinTime or in a dependency to that project.
